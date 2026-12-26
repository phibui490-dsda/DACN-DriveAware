"""Thống kê trên cửa sổ trượt: PERCLOS, chớp mắt, ngáp, nhìn lệch, mắt đờ đẫn."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import EyesConfig, HeadConfig, HypnosisConfig, MouthConfig, PerclosConfig
from .features import FrameMetrics

# Thứ tự đặc trưng đưa vào model Random Forest (phải giống lúc huấn luyện)
FEATURE_NAMES = (
    "perclos", "mean_ear_norm", "min_ear_norm", "blink_rate", "mean_blink_dur", "yawn_count",
    "mean_mar", "mean_abs_yaw", "mean_abs_pitch", "away_ratio", "longest_closure_s",
    "droop_ratio", "gaze_std", "head_std",
)
_LOST_DOWN_FRAC = 0.3  # mất mặt khi |pitch| lớn nhất trong _LOST_LOOKBACK_S trước đó > 30% ngưỡng pitch => cúi đầu quá sâu
_LOST_LOOKBACK_S = 1.0
_MAX_DT = 0.5 # giới hạn bước thời gian để khung hình bị treo không làm lệch thống kê


@dataclass(frozen=True)
class Observation:
    ts: float
    window_fill: float = 0.0
    perclos: float = 0.0
    closure_s: float = 0.0
    away_s: float = 0.0
    no_face_s: float = 0.0
    stare_s: float = 0.0
    yawn_count: int = 0
    blink_rate: float = 0.0
    mean_blink_dur: float = 0.0
    mean_ear_norm: float = 1.0
    min_ear_norm: float = 1.0
    mean_mar: float = 0.0
    mean_abs_yaw: float = 0.0
    mean_abs_pitch: float = 0.0
    away_ratio: float = 0.0
    longest_closure_s: float = 0.0
    droop_ratio: float = 0.0
    gaze_std: float = 0.0
    head_std: float = 0.0
    slow_blink_count: int = 0  # số lần nhắm mắt chậm trong cửa sổ (chỉ dùng cho luật)
    lost_while_down: bool = False  # mất mặt ngay sau khi đầu đã cúi/nghiêng nhiều (chỉ dùng cho luật)

    def feature_vector(self) -> list[float]:
        return [float(getattr(self, name)) for name in FEATURE_NAMES]


class TemporalAnalyzer:
    def __init__(self, eyes: EyesConfig, mouth: MouthConfig, head: HeadConfig,
                 perclos: PerclosConfig, hypnosis: HypnosisConfig):
        self.eyes, self.mouth, self.head, self.perclos = eyes, mouth, head, perclos
        self.hypnosis = hypnosis
        self.reset()

    def reset(self) -> None:
        self._prev_ts: float | None = None
        # (ts, dt, valid, closed, drooped, ear_norm, mar, yaw, pitch, gaze_x, gaze_y, away)
        self._samples: deque[tuple] = deque()
        self._closures: deque[tuple[float, float]] = deque()
        self._yawns: deque[float] = deque()
        self._closure_s = 0.0
        self._yawn_run = 0.0
        self._yawn_counted = False
        self._away_s = 0.0
        self._no_face_s = 0.0
        self._gaze_away = False
        self._had_face = False
        self._recent_pitch: deque[tuple[float, float]] = deque()  # (ts, |pitch|) trong _LOST_LOOKBACK_S gần nhất
        self._lost_while_down = False

    def update(self, m: FrameMetrics) -> Observation:
        self.push(m)
        return self.observe(m.ts)

    def push(self, m: FrameMetrics) -> None:
        dt = 0.0 if self._prev_ts is None else min(max(m.ts - self._prev_ts, 0.0), _MAX_DT)
        self._prev_ts = m.ts

        if not m.face_found:
            if self._had_face:
                # Mặt biến mất ngay sau khi đầu đã nghiêng/cúi nhiều: là cúi đầu quá sâu, không phải rời khỏi khung hình
                peak = max((p for _, p in self._recent_pitch), default=0.0)
                self._lost_while_down = peak > _LOST_DOWN_FRAC * self.head.pitch_limit_deg
                self._had_face = False
            self._no_face_s += dt
            self._end_closure(m.ts)
            self._yawn_run, self._yawn_counted, self._away_s = 0.0, False, 0.0
            self._gaze_away = False
            self._samples.append((m.ts, dt, False, False, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False))
            return

        self._no_face_s = 0.0
        self._had_face, self._lost_while_down = True, False
        self._recent_pitch.append((m.ts, abs(m.pitch)))
        while self._recent_pitch and m.ts - self._recent_pitch[0][0] > _LOST_LOOKBACK_S:
            self._recent_pitch.popleft()
        closed = m.ear_norm < self.eyes.closed_ratio
        drooped = (not closed) and (m.ear_norm < self.eyes.droop_ratio)
        head_away = abs(m.yaw) > self.head.yaw_limit_deg or abs(m.pitch) > self.head.pitch_limit_deg
        # Mắt nhắm thì vị trí mống mắt không đáng tin: giữ nguyên kết luận gần nhất
        if not closed:
            self._gaze_away = float(np.hypot(m.gaze_x, m.gaze_y)) > self.head.gaze_limit
        away = head_away or self._gaze_away

        self._track_eyes(closed, dt, m.ts)
        self._track_mouth(m.mar > self.mouth.yawn_mar, dt, m.ts)
        self._away_s = self._away_s + dt if away else 0.0
        self._samples.append((m.ts, dt, True, closed, drooped, m.ear_norm, m.mar,
                              m.yaw, m.pitch, m.gaze_x, m.gaze_y, away))

    def _track_eyes(self, closed: bool, dt: float, ts: float) -> None:
        if closed:
            self._closure_s += dt
        else:
            self._end_closure(ts)

    def _end_closure(self, ts: float) -> None:
        if self._closure_s >= self.eyes.blink_min_s:
            self._closures.append((ts, self._closure_s))
        self._closure_s = 0.0

    def _track_mouth(self, open_wide: bool, dt: float, ts: float) -> None:
        if not open_wide:
            self._yawn_run, self._yawn_counted = 0.0, False
            return
        self._yawn_run += dt
        if self._yawn_run >= self.mouth.yawn_min_s and not self._yawn_counted:
            self._yawn_counted = True
            self._yawns.append(ts)

    def _prune(self, now: float) -> None:
        horizon = now - self.perclos.window_s
        while self._samples and self._samples[0][0] < horizon:
            self._samples.popleft()
        while self._closures and self._closures[0][0] < horizon:
            self._closures.popleft()
        while self._yawns and self._yawns[0] < horizon:
            self._yawns.popleft()

    def _compute_stare_s(self, arr: np.ndarray, now: float) -> float:
        """Số giây mắt sụp mí mà ánh nhìn và đầu gần như đứng yên."""
        if not self.hypnosis.enabled:
            return 0.0
        sub = arr[arr[:, 0] >= now - self.hypnosis.min_stare_s]
        if len(sub) < 2:
            return 0.0
        dt = sub[:, 1]
        valid = sub[:, 2] > 0.5
        valid_t = float(dt[valid].sum())
        if valid_t < 0.8 * self.hypnosis.min_stare_s:
            return 0.0
        if float(dt[sub[:, 11] > 0.5].sum()) > 0.0:  # đang nhìn lệch hướng thì không tính
            return 0.0
        droop = float(dt[valid & (sub[:, 4] > 0.5)].sum() / valid_t)
        gaze_std = self._gaze_std(sub, valid)
        head_std = float(np.hypot(sub[valid, 7].std(), sub[valid, 8].std()))
        if (droop >= self.hypnosis.min_droop_ratio
                and gaze_std <= self.hypnosis.max_gaze_std
                and head_std <= self.hypnosis.max_head_std):
            return valid_t
        return 0.0

    @staticmethod
    def _gaze_std(arr: np.ndarray, valid: np.ndarray) -> float:
        # bỏ khung hình nhắm mắt vì mống mắt bị che
        seen = valid & (arr[:, 3] < 0.5)
        if not seen.any():
            return 0.0
        return float(np.hypot(arr[seen, 9].std(), arr[seen, 10].std()))

    def observe(self, now: float) -> Observation:
        self._prune(now)
        if not self._samples:
            return Observation(ts=now, closure_s=self._closure_s, away_s=self._away_s, no_face_s=self._no_face_s,
                               lost_while_down=self._lost_while_down)

        arr = np.array(self._samples, dtype=float)
        dt, valid = arr[:, 1], arr[:, 2] > 0.5
        total, valid_t = float(dt.sum()), float(dt[valid].sum())

        durations = [d for _, d in self._closures]
        # Chớp mắt gồm cả chớp chậm; từ microsleep_s trở lên là ngủ gật, không tính là chớp
        blinks = [d for d in durations if self.eyes.blink_min_s <= d < self.eyes.microsleep_s]
        slow_blinks = sum(1 for d in blinks if d > self.eyes.blink_max_s)
        longest = max(durations + [self._closure_s])
        fill = min(1.0, total / self.perclos.window_s)
        blink_rate = len(blinks) / total * 60.0 if total >= 5.0 else 0.0
        valid_ratio = (valid_t / total) if total > 0 else 0.0

        if valid_t <= 1e-6 or valid_ratio < self.perclos.min_valid_ratio:
            perclos = mean_ear = min_ear = mean_mar = yaw = pitch = droop_ratio = gaze_std = head_std = 0.0
            away_ratio = 1.0 if total > 0 else 0.0
            stare_s = 0.0
        else:
            closed, drooped, away = arr[:, 3] > 0.5, arr[:, 4] > 0.5, arr[:, 11] > 0.5
            perclos = float(dt[valid & closed].sum() / valid_t)
            droop_ratio = float(dt[valid & drooped].sum() / valid_t)
            ear = arr[valid, 5]
            mean_ear, min_ear = float(ear.mean()), float(np.percentile(ear, 5))
            mean_mar = float(arr[valid, 6].mean())
            yaw = float(np.abs(arr[valid, 7]).mean())
            pitch = float(np.abs(arr[valid, 8]).mean())
            gaze_std = self._gaze_std(arr, valid)
            head_std = float(np.hypot(arr[valid, 7].std(), arr[valid, 8].std()))
            away_ratio = float(dt[away | ~valid].sum() / total) if total > 0 else 0.0
            stare_s = self._compute_stare_s(arr, now)

        return Observation(
            ts=now, window_fill=fill, perclos=perclos, closure_s=self._closure_s,
            away_s=self._away_s, no_face_s=self._no_face_s, stare_s=stare_s,
            yawn_count=len(self._yawns), blink_rate=blink_rate,
            mean_blink_dur=float(np.mean(blinks)) if blinks else 0.0,
            mean_ear_norm=mean_ear, min_ear_norm=min_ear, mean_mar=mean_mar,
            mean_abs_yaw=yaw, mean_abs_pitch=pitch, away_ratio=away_ratio,
            longest_closure_s=float(longest), droop_ratio=droop_ratio,
            gaze_std=gaze_std, head_std=head_std, slow_blink_count=slow_blinks,
            lost_while_down=self._lost_while_down,
        )
