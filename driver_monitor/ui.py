"""Vẽ thông số lên khung hình webcam."""
from __future__ import annotations

import cv2
import numpy as np

from .states import Level, State
from .features import LEFT_EYE, LEFT_IRIS, MOUTH_CORNERS, MOUTH_PAIRS, RIGHT_EYE, RIGHT_IRIS
from .pipeline import FrameResult

_COLORS = {  # BGR
    State.CALIBRATING: (230, 160, 40),
    State.ALERT: (80, 200, 80),
    State.DROWSY: (50, 50, 230),
    State.DISTRACTED: (30, 140, 255),
    State.NO_FACE: (160, 160, 160),
}
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, s, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, _FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, _FONT, scale, color, thick, cv2.LINE_AA)


def _draw_landmarks(img, lm: np.ndarray) -> None:
    for idx in (RIGHT_EYE, LEFT_EYE):
        pts = lm[list(idx)].astype(np.int32)
        cv2.polylines(img, [pts], True, (255, 220, 0), 1, cv2.LINE_AA)
    for idx in (RIGHT_IRIS, LEFT_IRIS):
        cv2.circle(img, tuple(lm[idx].astype(int)), 2, (0, 255, 120), -1, cv2.LINE_AA)
    for a, b in MOUTH_PAIRS:
        cv2.line(img, tuple(lm[a].astype(int)), tuple(lm[b].astype(int)), (0, 200, 255), 1, cv2.LINE_AA)
    cv2.line(img, tuple(lm[MOUTH_CORNERS[0]].astype(int)), tuple(lm[MOUTH_CORNERS[1]].astype(int)),
             (0, 200, 255), 1, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, res: FrameResult, fps: float, draw_landmarks: bool = True,
                 perclos_warning: float = 0.15, muted: bool = False) -> np.ndarray:
    h, w = frame.shape[:2]
    d = res.decision
    color = _COLORS[d.state]

    if draw_landmarks and res.landmarks is not None:
        _draw_landmarks(frame, res.landmarks)

    if d.level == Level.CRITICAL and int(res.ts * 4) % 2 == 0:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)

    cv2.rectangle(frame, (0, 0), (w, 34), color, -1)
    title = d.state.value if d.level == Level.NONE else f"{d.state.value} - {d.level.name}"
    _text(frame, title, (10, 24), 0.7, (255, 255, 255), 2)
    _text(frame, f"{fps:4.1f} FPS" + ("  [MUTED]" if muted else ""), (w - 170, 24), 0.5)

    if res.calibration_progress is not None:
        _text(frame, "CALIBRATING: look straight, keep eyes open naturally", (10, h - 40), 0.55)
        cv2.rectangle(frame, (10, h - 28), (w - 10, h - 14), (60, 60, 60), -1)
        cv2.rectangle(frame, (10, h - 28), (10 + int((w - 20) * res.calibration_progress), h - 14), color, -1)
        return frame

    o, m = res.observation, res.metrics
    if o is not None:
        y = 56
        lines = (
            f"PERCLOS {o.perclos:5.1%}",
            f"EAR {m.ear:.2f} (x{m.ear_norm:.2f})  MAR {m.mar:.2f}",
            f"Yaw {m.yaw:+5.1f}  Pitch {m.pitch:+5.1f}",
            f"Gaze ({m.gaze_x:+.2f}, {m.gaze_y:+.2f})",
            f"Blinks {o.blink_rate:4.1f}/min (slow {o.slow_blink_count})  Yawns {o.yawn_count}",
        )
        for line in lines:
            _text(frame, line, (10, y))
            y += 22
        bar_w = 160
        cv2.rectangle(frame, (10, y), (10 + bar_w, y + 10), (60, 60, 60), -1)
        fill = int(bar_w * min(1.0, o.perclos / 0.5))
        bar_color = (50, 50, 230) if o.perclos >= perclos_warning else (80, 200, 80)
        cv2.rectangle(frame, (10, y), (10 + fill, y + 10), bar_color, -1)
        tick = 10 + int(bar_w * perclos_warning / 0.5)
        cv2.line(frame, (tick, y - 2), (tick, y + 12), (255, 255, 255), 1)

    for i, reason in enumerate(d.reasons[:3]):
        _text(frame, reason, (10, h - 14 - 22 * i), 0.6, color, 2)
    return frame
