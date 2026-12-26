from driver_monitor.states import Level, State
from scripts.evaluate import SCENARIOS, Trial, summarize


def test_thirty_trials_are_scored():
    assert len(SCENARIOS) * 3 == 30
    trial = Trial(State.DROWSY, start_ts=10.0)
    trial.add(State.ALERT, Level.NONE, 10.5, 0.02)
    trial.add(State.DROWSY, Level.WARNING, 12.0, 0.04)
    assert trial.predicted == State.DROWSY and trial.latency_s == 2.0
    assert round(trial.frame_ms) == 30

    s = summarize([(State.DROWSY, State.DROWSY), (State.ALERT, State.DISTRACTED), (State.ALERT, State.ALERT)])
    assert s["false_alarms"] == 1 and s["classes"]["DROWSY"]["recall"] == 1.0
    assert s["classes"]["ALERT"]["recall"] == 0.5


def test_also_accept_counts_as_expected():
    trial = Trial(State.NO_FACE, start_ts=0.0, also_accept=(State.DISTRACTED,))
    trial.add(State.DISTRACTED, Level.WARNING, 3.0, 0.02)
    assert trial.predicted == State.NO_FACE and trial.latency_s == 3.0
    strict = Trial(State.NO_FACE, start_ts=0.0)
    strict.add(State.DISTRACTED, Level.WARNING, 3.0, 0.02)
    assert strict.predicted == State.DISTRACTED and strict.latency_s is None
