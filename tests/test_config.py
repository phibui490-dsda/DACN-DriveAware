import pytest

from driver_monitor.config import load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg.perclos.window_s > 0 and 0 < cfg.eyes.closed_ratio < cfg.eyes.droop_ratio < 1


def test_typo_in_config_is_reported(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("eyes:\n  closed_ratioo: 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="closed_ratioo"):
        load_config(bad)


def test_partial_config_uses_defaults(tmp_path):
    f = tmp_path / "partial.yaml"
    f.write_text("eyes:\n  microsleep_s: 3.0\n", encoding="utf-8")
    cfg = load_config(f)
    assert cfg.eyes.microsleep_s == 3.0 and cfg.eyes.closed_ratio == 0.70
