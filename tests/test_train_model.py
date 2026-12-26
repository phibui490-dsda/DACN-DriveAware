"""Kiểm tra luồng train -> lưu -> nạp model bằng dữ liệu GIẢ trong thư mục tạm (không phải dữ liệu thật)."""
import csv
import sys

import numpy as np

from driver_monitor.config import load_config
from driver_monitor.decision import DecisionEngine, StateClassifier
from driver_monitor.states import State
from driver_monitor.temporal import FEATURE_NAMES
from scripts import train_model
from tests.test_decision import obs


def _write_fake_csv(path, rng):
    # Mỗi lớp có tâm khác nhau ở vài đặc trưng; 2 người để chia train/test theo subject.
    centers = {0: {"perclos": 0.05}, 1: {"perclos": 0.35, "mean_ear_norm": 0.6}, 2: {"away_ratio": 0.6}}
    base = {n: 0.5 for n in FEATURE_NAMES}
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject", "session", "label", *FEATURE_NAMES])
        for subject in ("a", "b", "c"):
            for label, shift in centers.items():
                for _ in range(40):
                    vec = {**base, **shift}
                    w.writerow([subject, "s1", label, *[vec[n] + rng.normal(0, 0.02) for n in FEATURE_NAMES]])


def test_train_save_load_and_use_in_engine(tmp_path, monkeypatch):
    _write_fake_csv(tmp_path / "fake_features.csv", np.random.default_rng(0))
    out = tmp_path / "model.joblib"
    monkeypatch.setattr(sys, "argv", ["train_model", "--data", "fake_features.csv", "--out", str(out)])
    monkeypatch.setattr(train_model, "resolve_path", lambda p: tmp_path if str(p) == "." else __import__("pathlib").Path(p))
    train_model.main()
    assert out.exists() and (tmp_path / "metrics.json").exists()

    clf = StateClassifier(out)
    cfg = load_config()
    engine = DecisionEngine(cfg.decision, cfg.eyes, cfg.head, cfg.perclos, cfg.hypnosis, clf)
    label, prob = clf.predict(obs(perclos=0.35, mean_ear_norm=0.6))
    assert label in ("alert", "drowsy", "distracted") and 0.0 <= prob <= 1.0
    assert engine.decide(obs()).state in (State.ALERT, State.DROWSY, State.DISTRACTED)
