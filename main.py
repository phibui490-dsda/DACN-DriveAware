"""Giám sát buồn ngủ và mất tập trung của tài xế qua webcam.

    python main.py                    # webcam mặc định
    python main.py --source 1         # webcam thứ 2
    python main.py --no-sound         # tắt âm thanh
Phím tắt: q thoát | c hiệu chuẩn lại | m tắt/bật tiếng | l bật/tắt vẽ mốc khuôn mặt
"""
from __future__ import annotations

import argparse
import logging
import time

import cv2

from driver_monitor.alert import AlertManager
from driver_monitor.camera import open_capture
from driver_monitor.config import load_config
from driver_monitor.database import Database
from driver_monitor.detector import FaceLandmarkDetector
from driver_monitor.pipeline import DriverMonitor
from driver_monitor.ui import draw_overlay


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Hệ thống giám sát buồn ngủ & mất tập trung của tài xế")
    ap.add_argument("--config", default=None, help="đường dẫn settings.yaml (mặc định config/settings.yaml)")
    ap.add_argument("--source", default=None, help="chỉ số camera (0,1,...) hoặc đường dẫn video")
    ap.add_argument("--no-sound", action="store_true", help="tắt cảnh báo âm thanh")
    ap.add_argument("--no-db", action="store_true", help="không ghi cơ sở dữ liệu")
    ap.add_argument("--skip-calibration", action="store_true", help="bỏ qua hiệu chuẩn 8 giây đầu")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    logging.basicConfig(level=cfg.display.log_level, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("main")

    source = args.source if args.source is not None else cfg.camera.source
    cap, is_camera, video_fps = open_capture(source, cfg.camera)

    cfg.alert.enabled = cfg.alert.enabled and not args.no_sound
    try:
        detector = FaceLandmarkDetector(cfg.detector)
    except FileNotFoundError as exc:
        cap.release()
        raise SystemExit(str(exc))

    monitor = DriverMonitor(
        cfg,
        detector=detector,
        db=Database(cfg.database.path) if cfg.database.enabled and not args.no_db else None,
        alert=AlertManager(cfg.alert),
        calibrate=False if args.skip_calibration else None,
    )
    monitor.start_session(str(source))
    log.info("Bắt đầu giám sát (nguồn: %s). Nhấn 'q' để thoát.", source)

    frame_idx, t_start, fps = 0, time.monotonic(), 0.0
    draw_lm = cfg.display.draw_landmarks
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log.info("Hết video / mất kết nối camera.")
                break
            if cfg.camera.mirror and is_camera:
                frame = cv2.flip(frame, 1)
            ts = time.monotonic() - t_start if is_camera else frame_idx / video_fps
            frame_idx += 1

            tick = time.perf_counter()
            result = monitor.process_frame(frame, ts)
            dt = max(time.perf_counter() - tick, 1e-6)
            fps = 0.9 * fps + 0.1 / dt if fps else 1.0 / dt

            if cfg.display.show_window:
                out = draw_overlay(frame, result, fps, draw_lm, cfg.perclos.warning,
                                   muted=monitor.alert.muted if monitor.alert else True)
                cv2.imshow("Driver Monitor", out)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    monitor.recalibrate()
                elif key == ord("m") and monitor.alert:
                    log.info("Âm thanh: %s", "TẮT" if monitor.alert.toggle_mute() else "BẬT")
                elif key == ord("l"):
                    draw_lm = not draw_lm
    except KeyboardInterrupt:
        log.info("Dừng theo yêu cầu.")
    finally:
        log.info("Tổng số lần phát cảnh báo: %d", monitor.alert_count)
        monitor.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
