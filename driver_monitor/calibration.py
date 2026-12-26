from __future__ import annotations

import numpy as np

from .config import CalibrationConfig
from .features import Baseline, RawMetrics


class Calibrator:
    """Thu thập chỉ số trong `duration_s` giây rồi tính giá trị chuẩn của tài xế."""

    def __init__(self, cfg: CalibrationConfig):
        self.cfg = cfg
        self.restart()

    def restart(self) -> None:
        self._start: float | None = None
        self._samples: list[RawMetrics] = []
        self.progress = 0.0

    def add(self, raw: RawMetrics | None, ts: float) -> None:
        if self._start is None:
            self._start = ts
        if raw is not None:
            self._samples.append(raw)
        self.progress = min(1.0, (ts - self._start) / max(self.cfg.duration_s, 1e-6))

    @property
    def finished(self) -> bool:
        return self.progress >= 1.0

    @property
    def enough_samples(self) -> bool:
        return len(self._samples) >= self.cfg.min_samples

    @property
    def eyes_open(self) -> bool:
        return bool(self._samples) and self.result().ear_open >= self.cfg.min_ear_open

    def result(self) -> Baseline:
        ears = np.array([s.ear for s in self._samples])
        return Baseline(
            ear_open=float(np.percentile(ears, 70)),
            yaw0=float(np.median([s.yaw for s in self._samples])),
            pitch0=float(np.median([s.pitch for s in self._samples])),
            gaze_x0=float(np.median([s.gaze_x for s in self._samples])),
            gaze_y0=float(np.median([s.gaze_y for s in self._samples])),
        )
