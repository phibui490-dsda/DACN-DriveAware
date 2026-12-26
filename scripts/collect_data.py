"""Thu dữ liệu có nhãn qua webcam để huấn luyện Random Forest.

Chạy:  python -m scripts.collect_data --subject minh_01
Phím:  0 = tỉnh táo | 1 = buồn ngủ (diễn lại: nhắm mắt lâu, ngáp, gật gù, đờ đẫn)
       2 = mất tập trung (quay/cúi đầu, liếc mắt) | p = tạm dừng | q = thoát
Khi chuyển nhãn (0/1/2), cửa sổ trượt tự reset để không trộn dữ liệu trạng thái cũ.
"""
from __future__ import annotations

import argparse
import csv
import logging
import time
from datetime import datetime

import cv2

from driver_monitor.camera import open_capture
from driver_monitor.config import load_config, resolve_path
from driver_monitor.detector import FaceLandmarkDetector
from driver_monitor.pipeline import DriverMonitor
from driver_monitor.temporal import FEATURE_NAMES
from driver_monitor.ui import draw_overlay

CSV_HEADER = ["subject", "session", "label", *FEATURE_NAMES]
LABEL_KEYS = {ord("0"): 0, ord("1"): 1, ord("2"): 2}
LABEL_TEXT = {0: "ALERT", 1: "DROWSY", 2: "DISTRACTED"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subject", required=True, help="mã người thu dữ liệu, vd: minh_01")
    ap.add_argument("--session", default=None, help="tên phiên thu (mặc định theo giờ hiện tại)")
    ap.add_argument("--source", default=None, help="chỉ số camera hoặc file video")
    ap.add_argument("--out", default="data/real_features.csv")
    args = ap.parse_args()
    logging.basicConfig(level="INFO", format="%(levelname)s %(message)s")

    cfg = load_config()
    cfg.alert.enabled = False
    cfg.decision.use_ml = False
    source = cfg.camera.source if args.source is None else args.source
    cap, is_camera, video_fps = open_capture(source, cfg.camera)

    monitor = DriverMonitor(cfg, detector=FaceLandmarkDetector(cfg.detector))
    session_id = args.session or datetime.now().strftime("%Y%m%d_%H%M%S")

    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()

    label, paused, rows, last_write = None, False, 0, -1e9
    frame_idx, t0, fps = 0, time.monotonic(), 0.0
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(CSV_HEADER)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if cfg.camera.mirror and is_camera:
                frame = cv2.flip(frame, 1)
            ts = time.monotonic() - t0 if is_camera else frame_idx / video_fps
            frame_idx += 1

            tick = time.perf_counter()
            res = monitor.process_frame(frame, ts)
            dt = max(time.perf_counter() - tick, 1e-6)
            fps = 0.9 * fps + 0.1 / dt if fps else 1.0 / dt

            o = res.observation
            ready = o is not None and o.window_fill >= cfg.perclos.min_window_fill
            if ready and label is not None and not paused and res.metrics.face_found and ts - last_write >= 1.0:
                last_write = ts
                writer.writerow([args.subject, session_id, label, *[round(v, 5) for v in o.feature_vector()]])
                rows += 1

            draw_overlay(frame, res, fps, draw_landmarks=True, perclos_warning=cfg.perclos.warning, muted=True)
            if res.calibration_progress is None:
                lbl_str = LABEL_TEXT.get(label, "none (press 0/1/2)")
                warm = "" if (label is None or ready) else f" [warming {o.window_fill:.0%}]"
                info = f"REC label={lbl_str}{' [PAUSED]' if paused else ''}{warm}  rows={rows}"
                cv2.putText(frame, info, (10, frame.shape[0] - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Collect Data", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                paused = not paused
                if not paused:
                    monitor.analyzer.reset()
                    monitor.engine.reset()
            elif key in LABEL_KEYS and LABEL_KEYS[key] != label:
                label = LABEL_KEYS[key]
                monitor.analyzer.reset()
                monitor.engine.reset()
                last_write = -1e9
    monitor.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Đã ghi {rows} dòng vào {out}. Huấn luyện bằng: python -m scripts.train_model")


if __name__ == "__main__":
    main()
