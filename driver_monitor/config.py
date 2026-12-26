"""Đọc cấu hình từ settings.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "settings.yaml"


def resolve_path(path: str | Path) -> Path:
    """Đường dẫn tương đối tính từ thư mục gốc của project."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


@dataclass
class CameraConfig:
    source: int | str = 0
    width: int = 640
    height: int = 480
    mirror: bool = True


@dataclass
class DetectorConfig:
    model_path: str = "models/face_landmarker.task"
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class CalibrationConfig:
    enabled: bool = True
    duration_s: float = 8.0
    min_samples: int = 60
    min_ear_open: float = 0.15


@dataclass
class EyesConfig:
    closed_ratio: float = 0.70
    droop_ratio: float = 0.85
    blink_min_s: float = 0.05
    blink_max_s: float = 0.50
    microsleep_s: float = 1.5


@dataclass
class MouthConfig:
    yawn_mar: float = 0.60
    yawn_min_s: float = 1.2


@dataclass
class HeadConfig:
    yaw_limit_deg: float = 25.0
    pitch_limit_deg: float = 20.0
    gaze_limit: float = 0.18
    distraction_s: float = 2.0
    no_face_s: float = 2.0


@dataclass
class PerclosConfig:
    window_s: float = 30.0
    warning: float = 0.15
    critical: float = 0.30
    min_window_fill: float = 0.5
    min_valid_ratio: float = 0.5


@dataclass
class HypnosisConfig:
    enabled: bool = True
    min_stare_s: float = 12.0
    max_gaze_std: float = 0.03
    max_head_std: float = 1.5
    min_droop_ratio: float = 0.30


@dataclass
class DecisionConfig:
    use_ml: bool = True
    model_path: str = "models/state_classifier.joblib"
    ml_threshold: float = 0.70
    yawn_count_warning: int = 2
    slow_blink_count: int = 3
    distraction_critical_s: float = 4.0
    recovery_s: float = 2.0


@dataclass
class AlertConfig:
    enabled: bool = True
    volume: float = 0.8
    warning_cooldown_s: float = 3.0
    critical_cooldown_s: float = 1.0


@dataclass
class DatabaseConfig:
    enabled: bool = True
    path: str = "data/driver_monitor.db"


@dataclass
class DisplayConfig:
    show_window: bool = True
    draw_landmarks: bool = True
    log_level: str = "INFO"


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    eyes: EyesConfig = field(default_factory=EyesConfig)
    mouth: MouthConfig = field(default_factory=MouthConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    perclos: PerclosConfig = field(default_factory=PerclosConfig)
    hypnosis: HypnosisConfig = field(default_factory=HypnosisConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)


def _section(cls: type, data: dict[str, Any] | None):
    data = data or {}
    valid = {f.name for f in fields(cls)}
    unknown = set(data) - valid
    if unknown:
        raise ValueError(f"Tham số không hợp lệ trong mục '{cls.__name__}': {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Mục hoặc tham số nào thiếu thì lấy giá trị mặc định."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    elif path:
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {cfg_path}")

    sections = {f.name: f.default_factory for f in fields(AppConfig)}
    unknown = set(raw) - set(sections)
    if unknown:
        raise ValueError(f"Mục cấu hình không hợp lệ: {sorted(unknown)}")

    return AppConfig(**{name: _section(cls, raw.get(name)) for name, cls in sections.items()})
