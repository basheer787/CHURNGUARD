"""Local, persistent log of retention outreach and follow-up outcomes."""
from datetime import date, datetime, timezone
from pathlib import Path
import os
import sqlite3

from .config import ROOT

_default_db = Path("/tmp/churnguard-retention.sqlite3") if os.getenv("VERCEL") == "1" else ROOT / "backend" / "data" / "retention_tracking.sqlite3"
TRACKING_DB = Path(os.getenv("RETENTION_DB_PATH", str(_default_db)))


def _connect():
    TRACKING_DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(TRACKING_DB)
    db.row_factory = sqlite3.Row
    return db


def initialize_tracking():
    with _connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS retention_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id TEXT NOT NULL,
                campaign TEXT NOT NULL,
                assignment_group TEXT NOT NULL CHECK (assignment_group IN ('Offer', 'Comparison')),
                action TEXT NOT NULL,
                outcome TEXT NOT NULL DEFAULT 'Pending' CHECK (outcome IN ('Pending', 'Retained', 'Churned')),
                created_at TEXT NOT NULL,
                followed_up_at TEXT
            )
        """)


def add_record(*, customer_id: str, campaign: str, assignment_group: str, action: str, outcome: str = "Pending"):
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as db:
        cur = db.execute(
            "INSERT INTO retention_records (customer_id,campaign,assignment_group,action,outcome,created_at,followed_up_at) VALUES (?,?,?,?,?,?,?)",
            (customer_id, campaign, assignment_group, action, outcome, created_at, date.today().isoformat() if outcome != "Pending" else None),
        )
        return dict(db.execute("SELECT * FROM retention_records WHERE id=?", (cur.lastrowid,)).fetchone())


def update_outcome(record_id: int, outcome: str):
    with _connect() as db:
        cur = db.execute(
            "UPDATE retention_records SET outcome=?, followed_up_at=? WHERE id=?",
            (outcome, date.today().isoformat() if outcome != "Pending" else None, record_id),
        )
        if not cur.rowcount:
            return None
        return dict(db.execute("SELECT * FROM retention_records WHERE id=?", (record_id,)).fetchone())


def list_records():
    with _connect() as db:
        rows = [dict(row) for row in db.execute("SELECT * FROM retention_records ORDER BY id DESC")]
    groups = []
    for group in ("Offer", "Comparison"):
        completed = [row for row in rows if row["assignment_group"] == group and row["outcome"] in ("Retained", "Churned")]
        groups.append({
            "assignment_group": group,
            "completed_followups": len(completed),
            "retained": sum(row["outcome"] == "Retained" for row in completed),
            "churned": sum(row["outcome"] == "Churned" for row in completed),
            "observed_churn_rate": (sum(row["outcome"] == "Churned" for row in completed) / len(completed)) if completed else None,
        })
    summary = {
        "total_records": len(rows),
        "offers": sum(row["assignment_group"] == "Offer" for row in rows),
        "comparison_records": sum(row["assignment_group"] == "Comparison" for row in rows),
        "pending_followups": sum(row["outcome"] == "Pending" for row in rows),
        "completed_followups": sum(row["outcome"] != "Pending" for row in rows),
        "groups": groups,
    }
    return {"records": rows, "summary": summary}
