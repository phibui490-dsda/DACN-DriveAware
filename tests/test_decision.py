import numpy as np
import pytest

from driver_monitor.config import load_config
from driver_monitor.decision import DecisionEngine
from driver_monitor.states import Level, State
from driver_monitor.temporal import Observation
from scripts.train_model import split_by_group, split_covering_classes


def obs(ts=100.0, **kw) -> Observation:
    base = dict(ts=ts, window_fill=1.0, perclos=0.0, closure_s=0.0, away_s=0.0, no_face_s=0.0,
                stare_s=0.0, yawn_count=0, blink_rate=15.0, mean_blink_dur=0.2, mean_ear_norm=1.0,
                min_ear_norm=0.9, mean_mar=0.1, mean_abs_yaw=2.0, mean_abs_pitch=2.0,
                away_ratio=0.0, longest_closure_s=0.2, droop_ratio=0.0, gaze_std=0.05, head_std=3.0)
    base.update(kw)
    return Observation(**base)


@pytest.fixture
def engine():
    cfg = load_config()
    return DecisionEngine(cfg.decision, cfg.eyes, cfg.head, cfg.perclos, cfg.hypnosis)


def test_normal_driver_is_alert(engine):
    d = engine.decide(obs())
    assert d.state == State.ALERT and d.level == Level.NONE


def test_microsleep_is_critical_drowsy(engine):
    d = engine.decide(obs(closure_s=1.6))
    assert (d.state, d.level) == (State.DROWSY, Level.CRITICAL)


@pytest.mark.parametrize("perclos,level", [(0.10, Level.NONE), (0.20, Level.WARNING), (0.35, Level.CRITICAL)])
def test_perclos_thresholds(engine, perclos, level):
    assert engine.decide(obs(perclos=perclos)).level == level


def test_drowsy_stare_warns(engine):
    d = engine.decide(obs(stare_s=12.5))
    assert (d.state, d.level) == (State.DROWSY, Level.WARNING)


def test_repeated_yawns_warn(engine):
    d = engine.decide(obs(yawn_count=2))
    assert (d.state, d.level) == (State.DROWSY, Level.WARNING)


@pytest.mark.parametrize("away,level", [(1.0, Level.NONE), (2.5, Level.WARNING), (4.5, Level.CRITICAL)])
def test_distraction_levels(engine, away, level):
    assert engine.decide(obs(away_s=away)).level == level


def test_no_face_state(engine):
    d = engine.decide(obs(no_face_s=2.5))
    assert d.state == State.NO_FACE and d.level == Level.WARNING


def test_recovery_delay_does_not_mutate_previous_decision(engine):
    first = engine.decide(obs(ts=10.0, closure_s=2.0))
    kept = engine.decide(obs(ts=10.5, mean_ear_norm=1.0))
    assert kept.state == State.DROWSY and kept is not first
    assert engine.decide(obs(ts=13.0)).state == State.ALERT


class FakeClassifier:
    def __init__(self, label, prob):
        self.label, self.prob = label, prob

    def predict(self, _):
        return self.label, self.prob


def test_ml_adds_warning_when_rules_see_nothing():
    cfg = load_config()
    eng = DecisionEngine(cfg.decision, cfg.eyes, cfg.head, cfg.perclos, cfg.hypnosis, FakeClassifier("drowsy", 0.9))
    d = eng.decide(obs(no_face_s=0.1))  # mất mặt thoáng qua 1 frame vẫn chạy ML
    assert (d.state, d.level) == (State.DROWSY, Level.WARNING) and d.ml_label == "drowsy"


def test_ml_never_downgrades_rule_critical():
    cfg = load_config()
    eng = DecisionEngine(cfg.decision, cfg.eyes, cfg.head, cfg.perclos, cfg.hypnosis, FakeClassifier("alert", 0.99))
    assert eng.decide(obs(closure_s=2.0)).level == Level.CRITICAL


def test_group_split_never_leaks_same_subject():
    subjects = np.array(["s1", "s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"])
    train, test = split_by_group(subjects, test_ratio=0.25, seed=42)
    assert set(subjects[train]).isdisjoint(set(subjects[test]))


def test_slow_blinks_warn(engine):
    d = engine.decide(obs(slow_blink_count=3))
    assert (d.state, d.level) == (State.DROWSY, Level.WARNING)


def test_split_keeps_all_classes_on_both_sides():
    groups = np.array(["a", "a", "b", "b", "c", "d"])
    y = np.array([0, 1, 0, 1, 0, 1])
    train, test = split_covering_classes(y, groups, 0.25, 0)
    assert set(y[train]) == {0, 1} and set(y[test]) == {0, 1}
    assert set(groups[train]).isdisjoint(groups[test])


def test_face_lost_while_head_down_is_distracted_not_no_face():
    from driver_monitor.config import load_config
    from driver_monitor.decision import DecisionEngine
    from driver_monitor.states import State
    from driver_monitor.temporal import Observation
    cfg = load_config()
    cfg.decision.use_ml = False
    eng = DecisionEngine.from_config(cfg)
    assert eng.decide(Observation(ts=1.0, no_face_s=2.5, lost_while_down=True)).state == State.DISTRACTED
    eng.reset()
    assert eng.decide(Observation(ts=2.0, no_face_s=2.5)).state == State.NO_FACE
