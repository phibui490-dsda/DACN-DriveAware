"""Quyết định trạng thái tài xế bằng luật ngưỡng, có thêm Random Forest nếu đã train."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import joblib
import numpy as np

from .config import DecisionConfig, EyesConfig, HeadConfig, HypnosisConfig, PerclosConfig, resolve_path
from .states import Level, State
from .temporal import FEATURE_NAMES, Observation

log = logging.getLogger(__name__)

CLASS_NAMES = ("alert", "drowsy", "distracted")


@dataclass
class Decision:
    state: State = State.ALERT
    level: Level = Level.NONE
    reasons: list[str] = field(default_factory=list)
    ml_label: str | None = None
    ml_prob: float | None = None


class StateClassifier:
    def __init__(self, path: str | Path):
        bundle = joblib.load(resolve_path(path))
        if tuple(bundle["feature_names"]) != tuple(FEATURE_NAMES):
            raise ValueError("Model được huấn luyện với bộ đặc trưng khác - hãy chạy lại scripts.train_model.")
        self.pipeline = bundle["pipeline"]
        self.classes = [CLASS_NAMES[int(c)] for c in self.pipeline.classes_]

    def predict(self, obs: Observation) -> tuple[str, float]:
        proba = self.pipeline.predict_proba(np.array([obs.feature_vector()]))[0]
        i = int(np.argmax(proba))
        return self.classes[i], float(proba[i])


class DecisionEngine:
    def __init__(self, cfg: DecisionConfig, eyes: EyesConfig, head: HeadConfig,
                 perclos: PerclosConfig, hypnosis: HypnosisConfig,
                 classifier: StateClassifier | None = None):
        self.cfg, self.eyes, self.head, self.perclos = cfg, eyes, head, perclos
        self.hypnosis = hypnosis
        self.classifier = classifier
        self._current = Decision()
        self._alert_since: float | None = None

    @classmethod
    def from_config(cls, app_cfg) -> "DecisionEngine":
        clf = None
        if app_cfg.decision.use_ml:
            path = resolve_path(app_cfg.decision.model_path)
            if path.exists():
                clf = StateClassifier(path)
                log.info("Đã nạp model AI: %s", path.name)
            else:
                log.warning("Chưa có model AI (%s) - chỉ dùng luật ngưỡng.", path)
        return cls(app_cfg.decision, app_cfg.eyes, app_cfg.head, app_cfg.perclos,
                   app_cfg.hypnosis, clf)

    def _drowsy_rule(self, o: Observation) -> tuple[Level, list[str]]:
        reasons: list[str] = []
        level = Level.NONE
        if o.closure_s >= self.eyes.microsleep_s:
            return Level.CRITICAL, [f"Eyes closed {o.closure_s:.1f}s"]
        if o.window_fill >= self.perclos.min_window_fill:
            if o.perclos >= self.perclos.critical:
                return Level.CRITICAL, [f"PERCLOS {o.perclos:.0%}"]
            if o.perclos >= self.perclos.warning:
                level = Level.WARNING
                reasons.append(f"PERCLOS {o.perclos:.0%}")
        if o.yawn_count >= self.cfg.yawn_count_warning:
            level = max(level, Level.WARNING)
            reasons.append(f"Yawning x{o.yawn_count}")
        if o.slow_blink_count >= self.cfg.slow_blink_count:
            level = max(level, Level.WARNING)
            reasons.append(f"Slow blinks x{o.slow_blink_count}")
        if self.hypnosis.enabled and o.stare_s >= self.hypnosis.min_stare_s:
            level = max(level, Level.WARNING)
            reasons.append(f"Drowsy stare {o.stare_s:.0f}s")
        return level, reasons

    def _distraction_rule(self, o: Observation) -> tuple[Level, list[str]]:
        if o.away_s >= self.cfg.distraction_critical_s:
            return Level.CRITICAL, [f"Looking away {o.away_s:.1f}s"]
        if o.away_s >= self.head.distraction_s:
            return Level.WARNING, [f"Looking away {o.away_s:.1f}s"]
        return Level.NONE, []

    def _rule_decision(self, o: Observation) -> Decision:
        if o.no_face_s >= self.head.no_face_s:
            level = Level.CRITICAL if o.no_face_s >= self.cfg.distraction_critical_s else Level.WARNING
            if o.lost_while_down:  # mặt mất ngay sau khi cúi/nghiêng đầu nhiều: cúi quá sâu, không phải rời khung hình
                return Decision(State.DISTRACTED, level, [f"Head down, face lost {o.no_face_s:.1f}s"])
            return Decision(State.NO_FACE, level, [f"No face {o.no_face_s:.1f}s"])
        d_lvl, d_rs = self._drowsy_rule(o)
        x_lvl, x_rs = self._distraction_rule(o)
        if d_lvl == Level.NONE and x_lvl == Level.NONE:
            return Decision()
        if d_lvl >= x_lvl:
            return Decision(State.DROWSY, d_lvl, d_rs)
        return Decision(State.DISTRACTED, x_lvl, x_rs)

    def decide(self, o: Observation) -> Decision:
        decision = self._rule_decision(o)

        if self.classifier and o.window_fill >= self.perclos.min_window_fill and o.no_face_s < self.head.no_face_s:
            label, prob = self.classifier.predict(o)
            decision.ml_label, decision.ml_prob = label, prob
            if label != "alert" and prob >= self.cfg.ml_threshold:
                ml_state = State.DROWSY if label == "drowsy" else State.DISTRACTED
                if decision.state == State.ALERT:
                    decision = Decision(ml_state, Level.WARNING, [f"AI model: {label} ({prob:.0%})"],
                                        ml_label=label, ml_prob=prob)
                elif decision.state == ml_state:
                    decision.reasons.append(f"AI agrees ({prob:.0%})")
        return self._smooth(decision, o.ts)

    def _smooth(self, new: Decision, ts: float) -> Decision:
        """Cảnh báo bật ngay lập tức; chỉ hạ về ALERT sau `recovery_s` giây ổn định."""
        if new.state == State.ALERT and self._current.state != State.ALERT:
            if self._alert_since is None:
                self._alert_since = ts
            if ts - self._alert_since < self.cfg.recovery_s:
                return replace(self._current, ml_label=new.ml_label, ml_prob=new.ml_prob)
        self._alert_since = None
        self._current = new
        return new

    def reset(self) -> None:
        self._current, self._alert_since = Decision(), None
