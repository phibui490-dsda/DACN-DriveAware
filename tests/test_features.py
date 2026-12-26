import cv2
import numpy as np
import pytest

from driver_monitor import features as F


def _eye(open_: bool) -> np.ndarray:
    top = -3.0 if open_ else -0.1
    return np.array([(0, 0), (3, top), (7, top), (10, 0), (7, -top), (3, -top)], dtype=float)


def test_ear_open_and_closed():
    assert F.eye_aspect_ratio(_eye(True)) == pytest.approx(0.6)
    assert F.eye_aspect_ratio(_eye(False)) < 0.05


def test_ear_degenerate_eye_returns_zero():
    assert F.eye_aspect_ratio(np.zeros((6, 2))) == 0.0


def test_mar_increases_when_mouth_opens():
    lm = np.zeros((478, 2))
    lm[78], lm[308] = (0, 0), (10, 0)

    def set_open(gap):
        for up, lo in F.MOUTH_PAIRS:
            lm[up], lm[lo] = (5, 0), (5, gap)
        return F.mouth_aspect_ratio(lm)

    assert set_open(0.5) < 0.1
    assert set_open(8.0) == pytest.approx(0.8)


def test_iris_gaze_center_and_shift():
    lm = np.zeros((478, 2))
    lm[33], lm[133] = (100, 100), (140, 100)
    lm[362], lm[263] = (200, 100), (240, 100)
    lm[468], lm[473] = (120, 100), (220, 100)
    gx, gy = F.iris_gaze_ratio(lm)
    assert gx == pytest.approx(0.0) and gy == pytest.approx(0.0)

    lm[468], lm[473] = (132, 100), (232, 100)  # liếc sang phải
    gx_r, _ = F.iris_gaze_ratio(lm)
    assert gx_r == pytest.approx(0.3)


def _project(yaw=0.0, pitch=0.0, size=(640, 480)) -> np.ndarray:
    w, h = size
    rvec = np.radians([pitch, yaw, 0.0]).reshape(3, 1)
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=float)
    pts, _ = cv2.projectPoints(F._MODEL_POINTS, rvec, np.array([0.0, 0.0, 1500.0]), cam, np.zeros(4))
    lm = np.zeros((478, 2))
    lm[list(F.POSE_IDX)] = pts.reshape(-1, 2)
    return lm


def test_head_pose_frontal_is_near_zero():
    yaw, pitch = F.HeadPoseEstimator().estimate(_project(), (640, 480))
    assert abs(yaw) < 3 and abs(pitch) < 3


@pytest.mark.parametrize("angle", [15, 30])
def test_head_pose_recovers_yaw_with_correct_sign(angle):
    est = F.HeadPoseEstimator()
    yaw_pos = est.estimate(_project(yaw=angle), (640, 480))[0]
    yaw_neg = est.estimate(_project(yaw=-angle), (640, 480))[0]
    assert abs(abs(yaw_pos) - angle) < 4 and abs(abs(yaw_neg) - angle) < 4
    assert yaw_pos * yaw_neg < 0


def test_head_pose_recovers_pitch():
    pitch = F.HeadPoseEstimator().estimate(_project(pitch=25), (640, 480))[1]
    assert abs(abs(pitch) - 25) < 4


def test_baseline_normalises_metrics():
    base = F.Baseline(ear_open=0.30, yaw0=5.0, pitch0=-2.0, gaze_x0=0.05)
    m = base.apply(F.RawMetrics(ear=0.15, mar=0.1, yaw=15.0, pitch=8.0, gaze_x=0.25), ts=1.0)
    assert m.ear_norm == pytest.approx(0.5)
    assert m.yaw == pytest.approx(10.0) and m.pitch == pytest.approx(10.0)
    assert m.gaze_x == pytest.approx(0.20)
