"""Kiểu dữ liệu dùng chung: trạng thái tài xế và mức cảnh báo."""
from __future__ import annotations

from enum import Enum, IntEnum


class State(str, Enum):
    CALIBRATING = "CALIBRATING"
    ALERT = "ALERT"            # tỉnh táo
    DROWSY = "DROWSY"          # buồn ngủ
    DISTRACTED = "DISTRACTED"  # mất tập trung
    NO_FACE = "NO_FACE"        # không thấy mặt


class Level(IntEnum):
    NONE = 0
    WARNING = 1
    CRITICAL = 2
