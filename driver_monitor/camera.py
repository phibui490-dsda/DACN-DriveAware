import cv2

from .config import CameraConfig


def open_capture(source, cfg: CameraConfig) -> tuple[cv2.VideoCapture, bool, float]:
    """Mở webcam hoặc file video, trả về (capture, là_webcam, fps)."""
    is_camera = str(source).isdigit()
    cap = cv2.VideoCapture(int(source) if is_camera else str(source))
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn video: {source}")
    if is_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    fps = cap.get(cv2.CAP_PROP_FPS)
    return cap, is_camera, fps if 1.0 <= fps <= 240.0 else 30.0
