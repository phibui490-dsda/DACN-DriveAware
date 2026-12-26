"""Các chỉ số tính từ mốc khuôn mặt: EAR, MAR, hướng nhìn và góc đầu."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Chỉ số mốc theo bản đồ 478 điểm của MediaPipe Face Landmarker
RIGHT_EYE = (33, 160, 158, 133, 153, 144)   # p1(góc ngoài), p2, p3 (mi trên), p4(góc trong), p5, p6 (mi dưới)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_IRIS = 468
LEFT_IRIS = 473
MOUTH_CORNERS = (78, 308)
MOUTH_PAIRS = ((81, 178), (13, 14), (311, 402))  # các cặp môi trên - môi dưới (viền trong)
POSE_IDX = (1, 152, 33, 263, 61, 291)             # mũi, cằm, khoé mắt trái/phải ảnh, khoé miệng trái/phải ảnh

# Mô hình 3D khuôn mặt trung bình tương ứng với POSE_IDX trong hệ toạ độ camera
_MODEL_POINTS = np.array(
    [(0.0, 0.0, 0.0), (0.0, 330.0, 65.0), (-225.0, -170.0, 135.0),
     (225.0, -170.0, 135.0), (-150.0, 150.0, 125.0), (150.0, 150.0, 125.0)],
    dtype=np.float64,
)


@dataclass(frozen=True)
class RawMetrics:
    """Chỉ số thô của 1 khung hình (chưa chuẩn hoá theo tài xế)."""
    ear: float
    mar: float
    yaw: float
    pitch: float
    gaze_x: float = 0.0
    gaze_y: float = 0.0


@dataclass(frozen=True)
class FrameMetrics:
    """Chỉ số đã chuẩn hoá theo hiệu chuẩn của tài xế."""
    ts: float
    face_found: bool
    ear: float = 0.0
    ear_norm: float = 1.0
    mar: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0


@dataclass
class Baseline:
    """Giá trị chuẩn của tài xế (mắt mở, đầu và ánh nhìn thẳng)."""
    ear_open: float = 0.30
    yaw0: float = 0.0
    pitch0: float = 0.0
    gaze_x0: float = 0.0
    gaze_y0: float = 0.0

    def apply(self, raw: RawMetrics, ts: float) -> FrameMetrics:
        return FrameMetrics(
            ts=ts, face_found=True, ear=raw.ear, ear_norm=raw.ear / max(self.ear_open, 1e-6),
            mar=raw.mar, yaw=raw.yaw - self.yaw0, pitch=raw.pitch - self.pitch0,
            gaze_x=raw.gaze_x - self.gaze_x0,
            gaze_y=raw.gaze_y - self.gaze_y0,
        )


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|). Mắt nhắm => EAR tiến về 0."""
    horizontal = _dist(eye[0], eye[3])
    if horizontal < 1e-6:
        return 0.0
    return (_dist(eye[1], eye[5]) + _dist(eye[2], eye[4])) / (2.0 * horizontal)


def mouth_aspect_ratio(lm: np.ndarray) -> float:
    """MAR = tổng độ mở dọc của 3 cặp điểm môi / (3 * chiều rộng miệng). Ngáp => MAR lớn."""
    width = _dist(lm[MOUTH_CORNERS[0]], lm[MOUTH_CORNERS[1]])
    if width < 1e-6:
        return 0.0
    return sum(_dist(lm[a], lm[b]) for a, b in MOUTH_PAIRS) / (3.0 * width)


def _single_eye_gaze(corner_a: np.ndarray, corner_b: np.ndarray, iris: np.ndarray) -> tuple[float, float] | None:
    left_c, right_c = (corner_a, corner_b) if corner_a[0] <= corner_b[0] else (corner_b, corner_a)
    axis = right_c - left_c
    width = float(np.linalg.norm(axis))
    if width < 1e-6:
        return None
    u = axis / width
    v = np.array([-u[1], u[0]])  # trục vuông góc hướng xuống dưới trong ảnh
    rel = iris - 0.5 * (left_c + right_c)
    return float(np.dot(rel, u) / width), float(np.dot(rel, v) / width)


def iris_gaze_ratio(lm: np.ndarray) -> tuple[float, float]:
    """Độ lệch tâm mống mắt tương đối trong khung mắt (0, 0 là nhìn chính giữa)."""
    samples = [
        _single_eye_gaze(lm[RIGHT_EYE[0]], lm[RIGHT_EYE[3]], lm[RIGHT_IRIS]),
        _single_eye_gaze(lm[LEFT_EYE[0]], lm[LEFT_EYE[3]], lm[LEFT_IRIS]),
    ]
    valid = [s for s in samples if s is not None]
    if not valid:
        return 0.0, 0.0
    return float(np.mean([s[0] for s in valid])), float(np.mean([s[1] for s in valid]))


def _wrap(angle: float) -> float:
    """Đưa góc về khoảng [-90, 90) để tránh nhảy ±180 độ."""
    return (angle + 90.0) % 180.0 - 90.0


class HeadPoseEstimator:
    """Ước lượng góc quay và cúi đầu bằng solvePnP."""

    def estimate(self, lm: np.ndarray, frame_size: tuple[int, int]) -> tuple[float, float]:
        w, h = frame_size
        image_pts = lm[list(POSE_IDX)].astype(np.float64)
        cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
        ok, rvec, _ = cv2.solvePnP(_MODEL_POINTS, image_pts, cam, np.zeros((4, 1)),
                                   flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return 0.0, 0.0
        rmat, _ = cv2.Rodrigues(rvec)
        pitch, yaw, _ = cv2.RQDecomp3x3(rmat)[0]
        return _wrap(yaw), _wrap(pitch)


def compute_raw_metrics(lm: np.ndarray, frame_size: tuple[int, int],
                        pose: HeadPoseEstimator) -> RawMetrics:
    ear = 0.5 * (eye_aspect_ratio(lm[list(RIGHT_EYE)]) + eye_aspect_ratio(lm[list(LEFT_EYE)]))
    yaw, pitch = pose.estimate(lm, frame_size)
    gaze_x, gaze_y = iris_gaze_ratio(lm)
    return RawMetrics(ear=ear, mar=mouth_aspect_ratio(lm), yaw=yaw, pitch=pitch,
                      gaze_x=gaze_x, gaze_y=gaze_y)
