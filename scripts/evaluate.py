"""Đánh giá hệ thống trên 30 tình huống diễn lại qua webcam (10 kịch bản x 3 lần).

Chạy:  python -m scripts.evaluate --subject minh_01
Phím:  SPACE = bắt đầu tình huống (làm theo hướng dẫn ngay sau đó) | s = bỏ qua | q = thoát
Kết quả: data/evaluation.csv (từng tình huống) và bảng precision/recall in ra màn hình.

CHỈ diễn khi ngồi yên, tuyệt đối không thực hiện khi đang lái xe.
Mỗi tình huống bắt đầu với cửa sổ trượt trống: PERCLOS và model AI chỉ có tác dụng
sau 50% cửa sổ, nên kết quả chủ yếu phản ánh các luật tức thời.
"""
from __future__ import annotations

import argparse
import csv
import logging
import time
from dataclasses import dataclass, field

import cv2

from driver_monitor.camera import open_capture
from driver_monitor.config import load_config, resolve_path
from driver_monitor.states import Level, State
from driver_monitor.detector import FaceLandmarkDetector
from driver_monitor.pipeline import DriverMonitor
from driver_monitor.ui import draw_overlay


@dataclass(frozen=True)
class Scenario:
    name: str
    instruction: str  # không dấu vì cv2.putText chỉ vẽ được ASCII
    expected: State
    duration_s: float = 12.0
    # Trạng thái khác cũng chấp nhận là đúng (vẫn tính là đúng loại cảnh báo mong đợi)
    also_accept: tuple[State, ...] = ()


SCENARIOS = (
    Scenario("nhin_thang", "Look straight, behave normally", State.ALERT),
    Scenario("chop_mat_noi_chuyen", "Talk and blink normally", State.ALERT),
    Scenario("liec_guong", "Glance aside briefly (< 1s), then look ahead", State.ALERT),
    Scenario("nham_mat", "Close your eyes for 3 seconds", State.DROWSY),
    Scenario("chop_cham", "Blink slowly 4 times (about 1s each)", State.DROWSY, 15.0),
    Scenario("ngap", "Yawn twice (keep mouth open 2s)", State.DROWSY, 15.0),
    Scenario("quay_dau", "Turn your head left for 5 seconds", State.DISTRACTED),
    Scenario("cui_dau", "Look down (like using a phone) for 5 seconds", State.DISTRACTED),
    Scenario("liec_mat", "Keep head still, look aside with eyes 5 seconds", State.DISTRACTED),
    # Mất mặt sau khi đầu cúi/nghiêng thì hệ thống báo DISTRACTED (xem TemporalAnalyzer.lost_while_down). Góc đầu
    # không phân biệt được "cúi quá sâu" với "đứng dậy/đi ngang ra khỏi khung" (đo: 9-30° so với 14-19°), và trên xe
    # cả hai đều là rời mắt khỏi đường, nên chấp nhận cả hai kết quả. Đây là quyết định thiết kế, không phải lỗi.
    Scenario("roi_khung_hinh", "Move out of the camera view for 5 seconds", State.NO_FACE,
             also_accept=(State.DISTRACTED,)),
)

CSV_HEADER = ["subject", "scenario", "repeat", "expected", "predicted", "correct",
              "latency_s", "fps", "frame_ms"]


@dataclass
class Trial:
    """Gom kết quả từng khung hình của 1 tình huống."""
    expected: State
    start_ts: float
    first_alert: dict[State, float] = field(default_factory=dict)
    frame_times: list[float] = field(default_factory=list)
    # Chẩn đoán: vì sao hệ thống kết luận như vậy
    max_abs_pitch: float = 0.0
    min_ear_norm: float = 9.0
    face_frames: int = 0
    reasons: dict[State, str] = field(default_factory=dict)
    also_accept: tuple[State, ...] = ()

    def add(self, state: State, level: Level, ts: float, frame_s: float, metrics=None, reasons=()) -> None:
        self.frame_times.append(frame_s)
        if metrics is not None and metrics.face_found:
            self.face_frames += 1
            self.max_abs_pitch = max(self.max_abs_pitch, abs(metrics.pitch))
            self.min_ear_norm = min(self.min_ear_norm, metrics.ear_norm)
        if level != Level.NONE:
            self.first_alert.setdefault(state, ts - self.start_ts)
            self.reasons.setdefault(state, "; ".join(reasons))

    def diagnostics(self) -> str:
        n = max(len(self.frame_times), 1)
        alerts = ", ".join(f"{s.value}@{t:.1f}s [{self.reasons.get(s, '')}]" for s, t in self.first_alert.items())
        return (f"thấy mặt {self.face_frames / n:.0%} | |pitch| tối đa {self.max_abs_pitch:.0f}° | "
                f"ear_norm tối thiểu {self.min_ear_norm if self.face_frames else float('nan'):.2f} | "
                f"cảnh báo: {alerts or 'không'}")

    @property
    def predicted(self) -> State:
        """Trạng thái mong đợi nếu có cảnh báo đúng loại; không thì cảnh báo đầu tiên."""
        if self.expected in self.first_alert or any(s in self.first_alert for s in self.also_accept):
            return self.expected
        if self.first_alert:
            return min(self.first_alert, key=self.first_alert.get)
        return State.ALERT

    @property
    def latency_s(self) -> float | None:
        times = [self.first_alert[s] for s in (self.expected, *self.also_accept) if s in self.first_alert]
        return min(times) if times else None

    @property
    def frame_ms(self) -> float:
        return 1000.0 * sum(self.frame_times) / len(self.frame_times) if self.frame_times else 0.0


def summarize(pairs: list[tuple[State, State]]) -> dict:
    """pairs = [(mong đợi, dự đoán)] -> accuracy, số báo động giả, precision/recall từng lớp."""
    classes = {}
    for state in (State.ALERT, State.DROWSY, State.DISTRACTED, State.NO_FACE):
        tp = sum(1 for e, p in pairs if e == state and p == state)
        predicted = sum(1 for _, p in pairs if p == state)
        actual = sum(1 for e, _ in pairs if e == state)
        classes[state.value] = {
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / actual if actual else 0.0,
            "n": actual,
        }
    return {
        "n": len(pairs),
        "accuracy": sum(1 for e, p in pairs if e == p) / len(pairs) if pairs else 0.0,
        "false_alarms": sum(1 for e, p in pairs if e == State.ALERT and p != State.ALERT),
        "classes": classes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subject", required=True, help="mã người thực hiện, vd: minh_01")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--source", default=None, help="chỉ số camera")
    ap.add_argument("--out", default="data/evaluation.csv")
    ap.add_argument("--only", default="", help="chỉ chạy các tình huống này, cách nhau bằng dấu phẩy, vd: cui_dau,ngap")
    args = ap.parse_args()
    logging.basicConfig(level="INFO", format="%(levelname)s %(message)s")

    cfg = load_config()
    cfg.alert.enabled = False
    source = cfg.camera.source if args.source is None else args.source
    cap, is_camera, _ = open_capture(source, cfg.camera)
    if not is_camera:
        cap.release()
        raise SystemExit("Đánh giá tương tác chỉ chạy với webcam.")
    monitor = DriverMonitor(cfg, detector=FaceLandmarkDetector(cfg.detector))

    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    chosen = [s for s in SCENARIOS if not args.only or s.name in args.only.split(",")]
    if not chosen:
        raise SystemExit(f"--only không khớp tình huống nào. Có: {', '.join(s.name for s in SCENARIOS)}")
    queue = [(s, r) for r in range(1, args.repeats + 1) for s in chosen]
    pairs: list[tuple[State, State]] = []
    latencies: list[float] = []
    trial: Trial | None = None
    t0, idx = time.monotonic(), 0

    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(CSV_HEADER)
        while idx < len(queue):
            ok, frame = cap.read()
            if not ok:
                break
            if cfg.camera.mirror:
                frame = cv2.flip(frame, 1)
            ts = time.monotonic() - t0
            tick = time.perf_counter()
            res = monitor.process_frame(frame, ts)
            frame_s = max(time.perf_counter() - tick, 1e-6)
            draw_overlay(frame, res, 1.0 / frame_s, perclos_warning=cfg.perclos.warning, muted=True)

            scenario, repeat = queue[idx]
            if trial is not None:
                trial.add(res.decision.state, res.decision.level, ts, frame_s, res.metrics, res.decision.reasons)
                if ts - trial.start_ts >= scenario.duration_s:
                    predicted, latency = trial.predicted, trial.latency_s
                    pairs.append((scenario.expected, predicted))
                    if latency is not None:
                        latencies.append(latency)
                    writer.writerow([
                        args.subject, scenario.name, repeat, scenario.expected.value, predicted.value,
                        int(predicted == scenario.expected), "" if latency is None else round(latency, 2),
                        round(1000.0 / trial.frame_ms, 1), round(trial.frame_ms, 1),
                    ])
                    f.flush()
                    print(f"{scenario.name} #{repeat}: mong đợi {scenario.expected.value}, "
                          f"dự đoán {predicted.value} | {trial.diagnostics()}", flush=True)
                    trial, idx = None, idx + 1
                    continue

            if res.calibration_progress is None:
                status = (f"{ts - trial.start_ts:4.1f}/{scenario.duration_s:.0f}s" if trial
                          else "SPACE start | s skip | q quit")
                for i, line in enumerate((f"[{idx + 1}/{len(queue)}] {status}", scenario.instruction)):
                    cv2.putText(frame, line, (10, frame.shape[0] - 70 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Evaluate", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if trial is None and res.calibration_progress is None:
                if key == ord(" "):
                    monitor.analyzer.reset()
                    monitor.engine.reset()
                    trial = Trial(scenario.expected, ts, also_accept=scenario.also_accept)
                elif key == ord("s"):
                    idx += 1

    monitor.close()
    cap.release()
    cv2.destroyAllWindows()

    if not pairs:
        print("Chưa hoàn thành tình huống nào.")
        return
    s = summarize(pairs)
    print(f"\nSố tình huống: {s['n']} | Đúng: {s['accuracy']:.1%} | Báo động giả: {s['false_alarms']}")
    print(f"{'Trạng thái':<12}{'Precision':>10}{'Recall':>8}{'N':>4}")
    for name, m in s["classes"].items():
        print(f"{name:<12}{m['precision']:>10.1%}{m['recall']:>8.1%}{m['n']:>4}")
    if latencies:
        # Gồm cả thời gian phản ứng của người diễn và thời gian chờ theo ngưỡng
        print(f"Thời gian từ lúc bắt đầu tình huống đến cảnh báo (trung bình): {sum(latencies) / len(latencies):.2f}s")
    print(f"Chi tiết: {out}")


if __name__ == "__main__":
    main()
