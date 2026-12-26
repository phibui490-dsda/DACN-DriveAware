"""Nối các bước: nhận mặt -> tính chỉ số -> phân tích -> quyết định -> cảnh báo -> lưu."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .alert import AlertManager
from .calibration import Calibrator
from .config import AppConfig
from .database import Database
from .decision import Decision, DecisionEngine
from .states import Level, State
from .features import Baseline, FrameMetrics, HeadPoseEstimator, compute_raw_metrics
from .temporal import Observation, TemporalAnalyzer

log = logging.getLogger(__name__)


@dataclass
class FrameResult:
    ts: float
    landmarks: np.ndarray | None
    metrics: FrameMetrics
    observation: Observation | None
    decision: Decision
    calibration_progress: float | None = None


class DriverMonitor:
    def __init__(self, cfg: AppConfig, detector=None, db: Database | None = None,
                 alert: AlertManager | None = None, calibrate: bool | None = None,
                 engine: DecisionEngine | None = None):
        self.cfg, self.detector, self.db, self.alert = cfg, detector, db, alert
        self.pose = HeadPoseEstimator()
        self.analyzer = TemporalAnalyzer(cfg.eyes, cfg.mouth, cfg.head, cfg.perclos, cfg.hypnosis)
        self.engine = engine or DecisionEngine.from_config(cfg)
        self.baseline = Baseline()
        self.calibrator = Calibrator(cfg.calibration)
        self.calibrating = cfg.calibration.enabled if calibrate is None else calibrate
        self._last_key: tuple | None = None
        self.alert_count = 0

    def start_session(self, source: str) -> None:
        if self.db:
            self.db.start_session(source, self.cfg)

    def process_frame(self, frame_bgr: np.ndarray, ts: float) -> FrameResult:
        h, w = frame_bgr.shape[:2]
        landmarks = self.detector.detect(frame_bgr, ts)
        raw = compute_raw_metrics(landmarks, (w, h), self.pose) if landmarks is not None else None

        if self.calibrating:
            self.calibrator.add(raw, ts)
            if self.calibrator.finished:
                self._finish_calibration()
            if self.calibrating:
                return FrameResult(ts, landmarks, FrameMetrics(ts, raw is not None), None,
                                   Decision(State.CALIBRATING), self.calibrator.progress)

        metrics = self.baseline.apply(raw, ts) if raw else FrameMetrics(ts, False)
        result = self.process_metrics(metrics)
        result.landmarks = landmarks
        return result

    def _finish_calibration(self) -> None:
        if not self.calibrator.enough_samples:
            log.warning("Hiệu chuẩn thất bại (không đủ khung hình có mặt) - thử lại.")
            self.calibrator.restart()
            return
        if not self.calibrator.eyes_open:
            log.warning("Hiệu chuẩn thất bại (mắt không mở tự nhiên) - thử lại.")
            self.calibrator.restart()
            return
        self.baseline = self.calibrator.result()
        self.calibrating = False
        self.analyzer.reset()
        self.engine.reset()
        log.info("Hiệu chuẩn xong: EAR mắt mở = %.3f", self.baseline.ear_open)
        if self.db:
            self.db.set_baseline(self.baseline.ear_open)

    def recalibrate(self) -> None:
        self.calibrator.restart()
        self.calibrating = True

    def process_metrics(self, m: FrameMetrics) -> FrameResult:
        obs = self.analyzer.update(m)
        decision = self.engine.decide(obs)
        if self.alert and self.alert.update(decision, m.ts):
            self.alert_count += 1
        self._log(m, obs, decision)
        return FrameResult(m.ts, None, m, obs, decision)

    def _log(self, m: FrameMetrics, obs: Observation, d: Decision) -> None:
        key = (d.state, d.level)
        if key != self._last_key:
            self._last_key = key
            if d.level != Level.NONE:
                log.warning("[%s/%s] %s", d.state.value, d.level.name, "; ".join(d.reasons))
            else:
                log.info("Trạng thái: %s", d.state.value)
            if self.db:
                self.db.log_event(m.ts, d.state.value, int(d.level), d.reasons, obs.perclos,
                                  m.ear_norm, m.yaw, m.pitch, d.ml_label, d.ml_prob)

    def close(self) -> None:
        if self.detector:
            self.detector.close()
        if self.alert:
            self.alert.close()
        if self.db:
            self.db.close()
