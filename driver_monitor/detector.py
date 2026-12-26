"""Lấy 478 mốc khuôn mặt bằng MediaPipe Face Landmarker."""
from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from .config import DetectorConfig, resolve_path


class FaceLandmarkDetector:
    def __init__(self, cfg: DetectorConfig):
        model = resolve_path(cfg.model_path)
        if not model.exists():
            raise FileNotFoundError(
                f"Chưa có model khuôn mặt: {model}\n"
                "Hãy chạy:  python -m scripts.download_model"
            )
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=cfg.min_detection_confidence,
            min_face_presence_confidence=cfg.min_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def detect(self, frame_bgr: np.ndarray, ts_s: float) -> np.ndarray | None:
        """Toạ độ pixel (478, 2), hoặc None nếu không thấy mặt."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # chế độ VIDEO bắt buộc timestamp tăng dần
        ts_ms = max(int(ts_s * 1000), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        result = self._landmarker.detect_for_video(image, ts_ms)
        if not result.face_landmarks:
            return None
        lm = result.face_landmarks[0]
        return np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float64)

    def close(self) -> None:
        self._landmarker.close()
