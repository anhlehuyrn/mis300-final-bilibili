"""SQLite persistence layer for historical trends, alerts, and session recovery.

Replaces fragile append-only JSON snapshots with an ACID SQLite store so:
1. Historical time-series trends survive restarts and power dashboard charts.
2. Community health alerts (bursts, negativity/toxicity spikes) are auditable.
3. No raw personally identifiable user data is persisted.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = os.getenv("STATS_DB_PATH", "community_health.db")


class StatsStore:
    """Lightweight SQLite store with WAL mode for concurrent reader/writer access."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS metrics_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_iso TEXT NOT NULL,
                    room_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    msg_rate_per_min REAL NOT NULL,
                    hourly_traffic INTEGER NOT NULL,
                    total_traffic INTEGER NOT NULL,
                    positive_ratio REAL NOT NULL,
                    neutral_ratio REAL NOT NULL,
                    negative_ratio REAL NOT NULL,
                    toxicity_ratio REAL NOT NULL,
                    health_score REAL NOT NULL,
                    top_keywords_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_metrics_room_ts
                    ON metrics_history(room_id, id DESC);

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_iso TEXT NOT NULL,
                    room_id TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    metric_value REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_room_ts
                    ON alerts(room_id, id DESC);
                """
            )

    def record_snapshot(
        self,
        *,
        room_id: str,
        mode: str,
        msg_rate_per_min: float,
        hourly_traffic: int,
        total_traffic: int,
        positive_ratio: float,
        neutral_ratio: float,
        negative_ratio: float,
        toxicity_ratio: float,
        health_score: float,
        top_keywords: List[Any],
        ts_iso: Optional[str] = None,
    ) -> None:
        ts = ts_iso or datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO metrics_history (
                    ts_iso, room_id, mode, msg_rate_per_min, hourly_traffic, total_traffic,
                    positive_ratio, neutral_ratio, negative_ratio, toxicity_ratio,
                    health_score, top_keywords_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    str(room_id),
                    mode,
                    round(float(msg_rate_per_min), 2),
                    int(hourly_traffic),
                    int(total_traffic),
                    round(float(positive_ratio), 4),
                    round(float(neutral_ratio), 4),
                    round(float(negative_ratio), 4),
                    round(float(toxicity_ratio), 4),
                    round(float(health_score), 1),
                    json.dumps(top_keywords[:10], ensure_ascii=False),
                ),
            )

    def record_alert(
        self,
        *,
        room_id: str,
        severity: str,
        alert_type: str,
        message: str,
        metric_value: float,
        ts_iso: Optional[str] = None,
    ) -> None:
        ts = ts_iso or datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (ts_iso, room_id, severity, alert_type, message, metric_value)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, str(room_id), severity, alert_type, message, round(float(metric_value), 3)),
            )

    def get_history(self, room_id: Optional[str] = None, limit: int = 120) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if room_id:
                rows = conn.execute(
                    """
                    SELECT ts_iso, room_id, mode, msg_rate_per_min, hourly_traffic, total_traffic,
                           positive_ratio, neutral_ratio, negative_ratio, toxicity_ratio, health_score
                    FROM metrics_history
                    WHERE room_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (str(room_id), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT ts_iso, room_id, mode, msg_rate_per_min, hourly_traffic, total_traffic,
                           positive_ratio, neutral_ratio, negative_ratio, toxicity_ratio, health_score
                    FROM metrics_history
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_recent_alerts(self, room_id: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if room_id:
                rows = conn.execute(
                    """
                    SELECT ts_iso, room_id, severity, alert_type, message, metric_value
                    FROM alerts
                    WHERE room_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (str(room_id), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT ts_iso, room_id, severity, alert_type, message, metric_value
                    FROM alerts
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_last_total_traffic(self, room_id: str) -> int:
        """Restore cumulative traffic counter on restart for true persistence."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT total_traffic FROM metrics_history WHERE room_id = ? ORDER BY id DESC LIMIT 1",
                (str(room_id),),
            ).fetchone()
        return int(row["total_traffic"]) if row else 0
