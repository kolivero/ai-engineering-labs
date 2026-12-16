"""SQLite storage for A/B test events (standard library only)."""

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta


@dataclass
class Event:
    request_id: str
    variant: str  # "A" or "B"
    model: str
    output: str
    latency_s: float
    timestamp: str  # UTC, ISO 8601
    success: bool | None = None  # None until an outcome is recorded
    error: str | None = None


SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    request_id    TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    variant       TEXT NOT NULL,
    model         TEXT NOT NULL,
    output        TEXT NOT NULL,
    latency_s     REAL NOT NULL,
    timestamp     TEXT NOT NULL,
    success       INTEGER,
    error         TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_experiment ON events (experiment_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events (timestamp);
"""

COLUMNS = "request_id, variant, model, output, latency_s, timestamp, success, error"


def utc_now() -> datetime:
    return datetime.now(UTC)


class EventStore:
    """Durable event log. Use ":memory:" (the default) for a throwaway store."""

    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")  # readers don't block writers
        self._db.executescript(SCHEMA)

    def add(self, event: Event, experiment_id: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                f"INSERT INTO events ({COLUMNS}, experiment_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event.request_id,
                    event.variant,
                    event.model,
                    event.output,
                    event.latency_s,
                    event.timestamp,
                    None if event.success is None else int(event.success),
                    event.error,
                    experiment_id,
                ),
            )

    def set_outcome(self, request_id: str, success: bool) -> bool:
        """Record an outcome. False if the request is unknown (or already pruned)."""
        with self._lock, self._db:
            cursor = self._db.execute(
                "UPDATE events SET success = ? WHERE request_id = ?",
                (int(success), request_id),
            )
        return cursor.rowcount > 0

    def events(self, experiment_id: str, since: datetime | None = None) -> list[Event]:
        query = f"SELECT {COLUMNS} FROM events WHERE experiment_id = ?"
        params: list = [experiment_id]
        if since is not None:
            query += " AND timestamp >= ?"
            params.append(since.isoformat())
        query += " ORDER BY timestamp, rowid"
        with self._lock:
            rows = self._db.execute(query, params).fetchall()
        return [
            Event(
                request_id=r[0],
                variant=r[1],
                model=r[2],
                output=r[3],
                latency_s=r[4],
                timestamp=r[5],
                success=None if r[6] is None else bool(r[6]),
                error=r[7],
            )
            for r in rows
        ]

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def prune(self, older_than_days: float) -> int:
        """Delete events older than N days (any experiment). Returns rows deleted."""
        cutoff = utc_now() - timedelta(days=older_than_days)
        with self._lock, self._db:
            cursor = self._db.execute(
                "DELETE FROM events WHERE timestamp < ?", (cutoff.isoformat(),)
            )
        return cursor.rowcount

    def reset(self) -> int:
        """Delete everything. Returns rows deleted."""
        with self._lock, self._db:
            return self._db.execute("DELETE FROM events").rowcount

    def close(self) -> None:
        self._db.close()
