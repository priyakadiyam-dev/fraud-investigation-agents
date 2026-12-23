"""SQLite storage for payments, cases and a tamper-evident audit log."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS payments (
  transaction_id TEXT PRIMARY KEY, body TEXT NOT NULL, result TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cases (
  case_id TEXT PRIMARY KEY, status TEXT NOT NULL, score REAL NOT NULL,
  created_at TEXT NOT NULL, body TEXT NOT NULL, result TEXT, decision TEXT);
CREATE TABLE IF NOT EXISTS audit (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, actor TEXT NOT NULL,
  event TEXT NOT NULL, case_id TEXT NOT NULL, detail TEXT NOT NULL,
  previous TEXT NOT NULL, hash TEXT NOT NULL);
"""


def now() -> str:
    return datetime.now(UTC).isoformat()


class Store:
    def __init__(self, path: Path | str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def payment(self, transaction_id: str) -> tuple[dict, dict] | None:
        with self.lock:
            r = self.db.execute("SELECT body, result FROM payments WHERE transaction_id=?",
                                (transaction_id,)).fetchone()
        return (json.loads(r["body"]), json.loads(r["result"])) if r else None

    def payments(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT body FROM payments ORDER BY rowid").fetchall()
        return [json.loads(r["body"]) for r in rows]

    def save_payment(self, body: dict, result: dict, case: dict | None) -> None:
        """Store the payment and its case together, or neither."""
        with self.lock, self.db:
            self.db.execute("INSERT INTO payments VALUES (?,?,?)",
                            (body["transaction_id"], json.dumps(body, default=str),
                             json.dumps(result)))
            if case:
                self.db.execute(
                    "INSERT INTO cases (case_id,status,score,created_at,body) VALUES (?,?,?,?,?)",
                    (case["case_id"], "investigating", case["score"], now(),
                     json.dumps(case, default=str)))
                self._append("system", "case_opened", case["case_id"], {"score": case["score"]})

    def case(self, case_id: str) -> dict | None:
        with self.lock:
            r = self.db.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
        return self._row(r) if r else None

    def cases(self, status: str | None = None, limit: int = 100) -> list[dict]:
        q, args = "SELECT * FROM cases", []
        if status:
            q, args = q + " WHERE status=?", [status]
        with self.lock:
            rows = self.db.execute(q + " ORDER BY score DESC LIMIT ?", [*args, limit]).fetchall()
        return [self._row(r) for r in rows]

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        return d | {k: json.loads(d[k]) if d[k] else None for k in ("body", "result", "decision")}

    def move(self, case_id: str, old: str, new: str, actor: str, event: str, detail: dict,
             **columns: dict) -> bool:
        """Change status only if it is still `old`, and audit it in the same transaction."""
        if not set(columns) <= {"result", "decision"}:
            raise ValueError("Unexpected column")
        sets = "".join(f", {c}=?" for c in columns)
        with self.lock, self.db:
            n = self.db.execute(
                f"UPDATE cases SET status=?{sets} WHERE case_id=? AND status=?",
                (new, *(json.dumps(v) for v in columns.values()), case_id, old)).rowcount
            if n:
                self._append(actor, event, case_id, detail)
        return bool(n)

    def _append(self, actor: str, event: str, case_id: str, detail: dict) -> None:
        last = self.db.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
        previous = last["hash"] if last else "0" * 64
        row = (now(), actor, event, case_id, json.dumps(detail, sort_keys=True))
        self.db.execute(
            "INSERT INTO audit (at,actor,event,case_id,detail,previous,hash) "
            "VALUES (?,?,?,?,?,?,?)",
            (*row, previous, self._digest(row, previous)))

    @staticmethod
    def _digest(row: tuple, previous: str) -> str:
        return hashlib.sha256(json.dumps([*row, previous]).encode()).hexdigest()

    def audit(self, case_id: str | None = None) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM audit ORDER BY seq").fetchall()
        return [dict(r) for r in rows if case_id in (None, r["case_id"])]

    def audit_intact(self) -> bool:
        """Recompute the chain. Any edited or removed middle entry breaks it."""
        previous = "0" * 64
        for r in self.audit():
            row = (r["at"], r["actor"], r["event"], r["case_id"], r["detail"])
            if r["previous"] != previous or r["hash"] != self._digest(row, previous):
                return False
            previous = r["hash"]
        return True
