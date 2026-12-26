"""Tải model MediaPipe Face Landmarker (~3.7 MB) về thư mục models/.

Chạy:  python -m scripts.download_model
"""
from __future__ import annotations

import sys
import urllib.request

from driver_monitor.config import resolve_path

URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/1/face_landmarker.task")
DEST = resolve_path("models/face_landmarker.task")


def main() -> int:
    if DEST.exists():
        print(f"Đã có sẵn: {DEST}")
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"Đang tải {URL}")
    part = DEST.with_name(DEST.name + ".part")  # tải dở thì không để lại file model hỏng
    try:
        urllib.request.urlretrieve(URL, part)
        part.replace(DEST)
    except Exception as exc:
        part.unlink(missing_ok=True)
        print(f"Lỗi tải model: {exc}\nHãy tải thủ công từ URL trên và đặt vào {DEST}")
        return 1
    print(f"Xong ({DEST.stat().st_size / 1e6:.1f} MB): {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
