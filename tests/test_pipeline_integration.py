from pathlib import Path

import numpy as np
import pytest

from driver_monitor.config import load_config
from driver_monitor.database import Database
from driver_monitor.decision import DecisionEngine
from driver_monitor.states import Level, State
from driver_monitor.pipeline import DriverMonitor

FIXTURE = np.load(Path(__file__).parent / "fixtures" / "face_landmarks.npz")
FRAME = np.zeros((int(FIXTURE["size"][1]), int(FIXTURE["size"][0]), 3), dtype=np.uint8)
FPS = 30


class FakeDetector:
    def __init__(self):
        self.mode = "open"

    def detect(self, frame, ts):
        return None if self.mode == "none" else FIXTURE[self.mode]

    def close(self):
        pass


@pytest.fixture
def monitor():
    cfg = load_config()
    cfg.decision.use_ml = False
    cfg.calibration.duration_s = 3
    cfg.calibration.min_samples = 30
    det, db = FakeDetector(), Database(":memory:")
    mon = DriverMonitor(cfg, detector=det, db=db, engine=DecisionEngine.from_config(cfg))
    mon.start_session("test")
    mon.fake = det
    return mon


def run(mon, seconds, t0, mode):
    mon.fake.mode = mode
    res = None
    for i in range(round(seconds * FPS)):
        res = mon.process_frame(FRAME, t0 + i / FPS)
    return res, t0 + seconds


def test_calibration_learns_real_open_eye_ear(monitor):
    res, t = run(monitor, 1.0, 0.0, "open")
    assert res.decision.state == State.CALIBRATING and res.calibration_progress is not None
    res, t = run(monitor, 3.0, t, "open")
    assert not monitor.calibrating
    assert 0.25 < monitor.baseline.ear_open < 0.40


def test_open_eyes_stay_alert_after_calibration(monitor):
    _, t = run(monitor, 4.5, 0.0, "open")
    res, _ = run(monitor, 5.0, t, "open")
    assert res.decision.state == State.ALERT and res.observation.perclos == 0.0


def test_closed_eyes_trigger_critical_drowsy_and_log_event(monitor):
    _, t = run(monitor, 4.5, 0.0, "open")
    res, t = run(monitor, 2.0, t, "closed")
    assert (res.decision.state, res.decision.level) == (State.DROWSY, Level.CRITICAL)
    events = monitor.db.events(monitor.db.session_id)
    assert any(e["state"] == "DROWSY" and e["level"] == 2 for e in events)


def test_yawn_landmarks_are_detected(monitor):
    _, t = run(monitor, 4.5, 0.0, "open")
    for _ in range(2):
        _, t = run(monitor, 2.0, t, "yawn")
        _, t = run(monitor, 1.0, t, "open")
    res, _ = run(monitor, 0.2, t, "open")
    assert res.observation.yawn_count == 2
    assert res.decision.state == State.DROWSY


def test_face_lost_triggers_no_face(monitor):
    _, t = run(monitor, 4.5, 0.0, "open")
    res, _ = run(monitor, 2.5, t, "none")
    assert res.decision.state == State.NO_FACE


def test_calibration_retries_when_no_face(monitor):
    _, t = run(monitor, 3.5, 0.0, "none")
    assert monitor.calibrating
    _, t = run(monitor, 4.0, t, "open")
    assert not monitor.calibrating


def test_calibration_rejects_closed_eyes(monitor):
    _, t = run(monitor, 3.5, 0.0, "closed")
    assert monitor.calibrating
    run(monitor, 4.0, t, "open")
    assert not monitor.calibrating
