"""Xem lịch sử các phiên giám sát và sự kiện cảnh báo đã lưu trong SQLite.

Chạy:  python -m scripts.report              # danh sách phiên
       python -m scripts.report --session 1  # chi tiết sự kiện của phiên 1
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

from driver_monitor.config import load_config
from driver_monitor.database import Database


EXPORT_COLUMNS = ("session_id", "ts", "state", "level", "reasons", "perclos", "ear_norm",
                  "yaw", "pitch", "ml_label", "ml_prob")


def _fmt(ts: float | None) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "-"


def export_csv(db: Database, path: str | Path, session_id: int | None = None) -> int:
    """Xuất sự kiện ra CSV (UTF-8 có BOM để Excel đọc đúng tiếng Việt). Trả về số dòng."""
    ids = [session_id] if session_id is not None else sorted(s["id"] for s in db.list_sessions())
    rows = [e for i in ids for e in db.events(i)]
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(EXPORT_COLUMNS)
        writer.writerows([e[c] for c in EXPORT_COLUMNS] for e in rows)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=int, default=None)
    ap.add_argument("--db", default=None)
    ap.add_argument("--export", default=None, help="xuất sự kiện ra file CSV (mở bằng Excel)")
    args = ap.parse_args()
    db = Database(args.db or load_config().database.path)

    if args.export:
        n = export_csv(db, args.export, args.session)
        print(f"Đã xuất {n} sự kiện ra {args.export}")
        return

    if args.session is None:
        print(f"{'ID':>3}  {'Bắt đầu':<19}  {'Kết thúc':<19}  {'Nguồn':<14}  Cảnh báo")
        for s in db.list_sessions():
            counts = ", ".join(f"{r['state']}/L{r['level']}x{r['n']}" for r in db.event_summary(s["id"])) or "không có"
            print(f"{s['id']:>3}  {_fmt(s['started_at']):<19}  {_fmt(s['ended_at']):<19}  {str(s['source'])[:14]:<14}  {counts}")
        return
    for e in db.events(args.session):
        print(f"t={e['ts']:7.1f}s  {e['state']:<10s} L{e['level']}  PERCLOS={e['perclos']:.1%}  {e['reasons']}")


if __name__ == "__main__":
    main()
