import csv

from driver_monitor.database import Database
from scripts.report import export_csv


def test_session_and_events_roundtrip():
    db = Database(":memory:")
    sid = db.start_session("0")
    db.set_baseline(0.31)
    db.log_event(5.0, "DROWSY", 2, ["Eyes closed 1.6s"], 0.2, 0.1, 0.0, 0.0, None, None)
    db.log_event(9.0, "DISTRACTED", 1, ["Looking away 2.0s"], 0.0, 1.0, 40.0, 0.0, "distracted", 0.9)

    session = db.list_sessions()[0]
    assert session["id"] == sid and session["ear_baseline"] == 0.31
    summary = {(r["state"], r["level"]): r["n"] for r in db.event_summary(sid)}
    assert summary == {("DROWSY", 2): 1, ("DISTRACTED", 1): 1}
    assert len(db.events(sid)) == 2
    db.close()


def test_export_csv(tmp_path):
    db = Database(":memory:")
    db.start_session("test")
    db.log_event(1.0, "DROWSY", 2, ["Eyes closed 1.6s"], 0.2, 0.3, 0.0, 0.0, None, None)
    path = tmp_path / "events.csv"
    assert export_csv(db, path) == 1
    with path.open(encoding="utf-8-sig") as f:
        row = next(csv.DictReader(f))
    assert row["state"] == "DROWSY" and row["level"] == "2"
