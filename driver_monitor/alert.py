"""Phát tiếng bíp cảnh báo, âm được tạo bằng numpy nên không cần file."""
from __future__ import annotations

import logging
import os

import numpy as np

from .config import AlertConfig
from .decision import Decision
from .states import Level, State

log = logging.getLogger(__name__)
_SR = 22050

# (state, level) -> (danh sách tần số Hz, độ dài mỗi tiếng giây, khoảng nghỉ giây)
_PATTERNS: dict[tuple[State, Level], tuple[list[int], float, float]] = {
    (State.DROWSY, Level.WARNING): ([880], 0.35, 0.0),
    (State.DROWSY, Level.CRITICAL): ([1300, 800, 1300, 800], 0.18, 0.0),
    (State.DISTRACTED, Level.WARNING): ([660, 660], 0.15, 0.10),
    (State.DISTRACTED, Level.CRITICAL): ([1000, 1000, 1000], 0.15, 0.08),
    (State.NO_FACE, Level.WARNING): ([500], 0.30, 0.0),
    (State.NO_FACE, Level.CRITICAL): ([500, 700], 0.25, 0.05),
}


def _synth(freqs: list[int], tone_s: float, gap_s: float, volume: float) -> bytes:
    chunks = []
    for f in freqs:
        t = np.linspace(0, tone_s, int(_SR * tone_s), endpoint=False)
        env = np.minimum(1.0, np.minimum(t, tone_s - t) / 0.01)  # fade 10ms tránh tiếng "tách"
        chunks.append(np.sin(2 * np.pi * f * t) * env)
        if gap_s > 0:
            chunks.append(np.zeros(int(_SR * gap_s)))
    wave = np.concatenate(chunks) * volume
    return (wave * 32767).astype("<i2").tobytes()


class AlertManager:
    def __init__(self, cfg: AlertConfig):
        self.cfg = cfg
        self.muted = not cfg.enabled
        self._last_fire = -1e9
        self._sounds: dict = {}
        self._mixer = None
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame
            pygame.mixer.init(frequency=_SR, size=-16, channels=1)
            self._mixer = pygame.mixer
            for key, (freqs, tone, gap) in _PATTERNS.items():
                self._sounds[key] = pygame.mixer.Sound(buffer=_synth(freqs, tone, gap, cfg.volume))
        except Exception as exc:
            log.warning("Không khởi tạo được âm thanh (%s) - dùng chuông terminal.", exc)

    def update(self, decision: Decision, ts: float) -> bool:
        """Trả về True nếu vừa phát tiếng."""
        if self.muted or decision.level == Level.NONE:
            return False
        cooldown = (self.cfg.critical_cooldown_s if decision.level == Level.CRITICAL
                    else self.cfg.warning_cooldown_s)
        if ts - self._last_fire < cooldown:
            return False
        self._last_fire = ts
        sound = self._sounds.get((decision.state, decision.level))
        if sound is not None:
            sound.play()
        else:
            print("\a", end="", flush=True)
        return True

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted

    def close(self) -> None:
        if self._mixer is not None:
            self._mixer.quit()
