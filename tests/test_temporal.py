import pytest

from driver_monitor.config import load_config
from driver_monitor.features import FrameMetrics
from driver_monitor.temporal import FEATURE_NAMES, TemporalAnalyzer

FPS = 30


@pytest.fixture
def analyzer():
    c = load_config()
    return TemporalAnalyzer(c.eyes, c.mouth, c.head, c.perclos, c.hypnosis)


def feed(an, seconds, t0=0.0, face_found=True, **kw):
    obs = None
    for i in range(round(seconds * FPS)):
        obs = an.update(FrameMetrics(ts=t0 + i / FPS, face_found=face_found, **kw))
    return obs, t0 + seconds


def test_observe_empty_window_does_not_crash(analyzer):
    obs = analyzer.observe(0.0)
    assert obs.perclos == 0.0 and obs.window_fill == 0.0


def test_open_eyes_give_zero_perclos(analyzer):
    obs, _ = feed(analyzer, 10, ear_norm=1.0)
    assert obs.perclos == 0.0 and obs.closure_s == 0.0


def test_perclos_matches_closed_fraction(analyzer):
    obs, t = feed(analyzer, 8, ear_norm=1.0)
    for _ in range(3):
        obs, t = feed(analyzer, 1, t0=t, ear_norm=0.2)
        obs, t = feed(analyzer, 1, t0=t, ear_norm=1.0)
    assert obs.perclos == pytest.approx(3.0 / 14.0, abs=0.03)


def test_perclos_ignored_when_mostly_no_face(analyzer):
    _, t = feed(analyzer, 15, face_found=False)
    obs, _ = feed(analyzer, 2, t0=t, ear_norm=0.1)  # chỉ 2/17s thấy mặt => không thổi phồng PERCLOS
    assert obs.perclos == 0.0


def test_blink_is_counted_not_as_long_closure(analyzer):
    _, t = feed(analyzer, 5, ear_norm=1.0)
    _, t = feed(analyzer, 0.2, t0=t, ear_norm=0.2)
    obs, _ = feed(analyzer, 5, t0=t, ear_norm=1.0)
    assert obs.blink_rate > 0 and obs.longest_closure_s < 0.5
    assert obs.mean_blink_dur == pytest.approx(0.2, abs=0.05)


def test_continuous_closure_is_tracked_live(analyzer):
    _, t = feed(analyzer, 2, ear_norm=1.0)
    obs, _ = feed(analyzer, 2.0, t0=t, ear_norm=0.1)
    assert obs.closure_s == pytest.approx(2.0, abs=0.1)


def test_yawn_needs_minimum_duration(analyzer):
    _, t = feed(analyzer, 2, mar=0.1)
    obs, t = feed(analyzer, 0.5, t0=t, mar=0.8)
    assert obs.yawn_count == 0
    obs, t = feed(analyzer, 0.3, t0=t, mar=0.1)
    obs, t = feed(analyzer, 2.0, t0=t, mar=0.8)
    assert obs.yawn_count == 1


def test_looking_away_via_head_and_gaze(analyzer):
    _, t = feed(analyzer, 2, yaw=0.0)
    obs, t = feed(analyzer, 3, t0=t, yaw=40.0)
    assert obs.away_s == pytest.approx(3.0, abs=0.1)
    obs, t = feed(analyzer, 0.5, t0=t, yaw=0.0)
    assert obs.away_s == 0.0
    obs, _ = feed(analyzer, 3, t0=t, gaze_x=0.25)  # liếc mắt không quay đầu
    assert obs.away_s == pytest.approx(3.0, abs=0.1)


def test_drowsy_stare_triggers_stare_s(analyzer):
    # Mắt sụp mí lửng (0.78) + ánh nhìn và đầu đứng yên 13s
    obs, _ = feed(analyzer, 13, ear_norm=0.78, yaw=0.0, pitch=0.0, gaze_x=0.0, gaze_y=0.0)
    assert obs.stare_s >= 10.0 and obs.droop_ratio > 0.9


def test_window_forgets_old_events(analyzer):
    _, t = feed(analyzer, 3, ear_norm=0.1)
    obs, _ = feed(analyzer, 40, t0=t, ear_norm=1.0)
    assert obs.perclos == 0.0


def test_feature_vector_matches_feature_names(analyzer):
    obs, _ = feed(analyzer, 5)
    assert len(obs.feature_vector()) == len(FEATURE_NAMES)


def test_slow_blinks_are_counted(analyzer):
    _, t = feed(analyzer, 6, ear_norm=1.0)
    for _ in range(3):
        _, t = feed(analyzer, 0.8, t0=t, ear_norm=0.3)
        obs, t = feed(analyzer, 2, t0=t, ear_norm=1.0)
    assert obs.slow_blink_count == 3 and obs.mean_blink_dur > 0.5


def test_normal_blinks_are_not_slow(analyzer):
    t = 0.0
    for _ in range(5):
        _, t = feed(analyzer, 0.2, t0=t, ear_norm=0.3)
        obs, t = feed(analyzer, 2, t0=t, ear_norm=1.0)
    assert obs.slow_blink_count == 0 and obs.blink_rate > 0


def test_gaze_is_ignored_while_eyes_closed(analyzer):
    _, t = feed(analyzer, 3, ear_norm=1.0)
    obs, _ = feed(analyzer, 3, t0=t, ear_norm=0.2, gaze_x=0.5)
    assert obs.away_s == 0.0 and obs.gaze_std == 0.0


def test_blink_does_not_reset_side_glance(analyzer):
    _, t = feed(analyzer, 1.5, gaze_x=0.4)
    _, t = feed(analyzer, 0.2, t0=t, ear_norm=0.2)
    obs, _ = feed(analyzer, 1, t0=t, gaze_x=0.4)
    assert obs.away_s > 2.0


def test_face_lost_after_head_down_is_flagged(analyzer):
    _, t = feed(analyzer, 3.0, pitch=10.0)  # đang cúi (> 30% ngưỡng 20 độ)
    obs, _ = feed(analyzer, 2.5, t0=t, face_found=False)
    assert obs.no_face_s >= 2.0
    assert obs.lost_while_down


def test_face_lost_while_looking_straight_is_not_flagged(analyzer):
    _, t = feed(analyzer, 3.0, pitch=2.0)
    obs, _ = feed(analyzer, 2.5, t0=t, face_found=False)
    assert not obs.lost_while_down


def test_lost_flag_clears_when_face_returns(analyzer):
    _, t = feed(analyzer, 3.0, pitch=10.0)
    _, t = feed(analyzer, 2.5, t0=t, face_found=False)
    obs, _ = feed(analyzer, 1.0, t0=t, pitch=0.0)
    assert not obs.lost_while_down

