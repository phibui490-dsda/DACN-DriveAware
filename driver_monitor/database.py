"""Lưu phiên chạy và cảnh báo vào SQLite."""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path

from .config import AppConfig, resolve_path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at REAL NOT NULL,
    ended_at REAL,
    source TEXT,
    ear_baseline REAL,
    config_json TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    ts REAL NOT NULL,
    state TEXT NOT NULL,
    level INTEGER NOT NULL,
    reasons TEXT,
    perclos REAL,
    ear_norm REAL,
    yaw REAL,
    pitch REAL,
    ml_label TEXT,
    ml_prob REAL
);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
"""


class Database:
    def __init__(self, path: str | Path):
        p = Path(path) if str(path) == ":memory:" else resolve_path(path)
        if str(path) != ":memory:":
            p.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(p))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.session_id: int | None = None

    def start_session(self, source: str, cfg: AppConfig | None = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO sessions (started_at, source, config_json) VALUES (?, ?, ?)",
            (time.time(), source, json.dumps(asdict(cfg), default=str) if cfg else None),
        )
        self.conn.commit()
        self.session_id = int(cur.lastrowid)
        return self.session_id

    def set_baseline(self, ear_baseline: float) -> None:
        self.conn.execute("UPDATE sessions SET ear_baseline=? WHERE id=?", (ear_baseline, self.session_id))
        self.conn.commit()

    def log_event(self, ts: float, state: str, level: int, reasons: list[str], perclos: float,
                  ear_norm: float, yaw: float, pitch: float, ml_label: str | None, ml_prob: float | None) -> None:
        self.conn.execute(
            "INSERT INTO events (session_id, ts, state, level, reasons, perclos, ear_norm, yaw, pitch, ml_label, ml_prob)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (self.session_id, ts, state, level, "; ".join(reasons), perclos, ear_norm, yaw, pitch, ml_label, ml_prob),
        )
        self.conn.commit()

    def end_session(self) -> None:
        if self.session_id is not None:
            self.conn.execute("UPDATE sessions SET ended_at=? WHERE id=?", (time.time(), self.session_id))
            self.conn.commit()

    def list_sessions(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM sessions ORDER BY id DESC").fetchall()

    def event_summary(self, session_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT state, level, COUNT(*) AS n FROM events WHERE session_id=? AND state!='ALERT' "
            "GROUP BY state, level ORDER BY state, level", (session_id,)
        ).fetchall()

    def events(self, session_id: int) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM events WHERE session_id=? ORDER BY ts", (session_id,)).fetchall()

    def close(self) -> None:
        self.end_session()
        self.conn.close()
