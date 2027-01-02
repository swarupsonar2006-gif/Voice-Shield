"""
Voice Shield — Metadata-Only SQLite Alert Store

Privacy guarantee:
  - Stores ONLY risk scores, timestamps, flags, and reason strings.
  - Raw audio bytes and full filesystem paths are NEVER persisted.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class AlertStore:
    """Lightweight stdlib SQLite store for detection alert history."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    filename TEXT,
                    risk_score INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    spoof_score REAL,
                    speaker_matched INTEGER,
                    scam_triggered INTEGER NOT NULL DEFAULT 0,
                    splice_detected INTEGER NOT NULL DEFAULT 0,
                    signals_triggered_json TEXT NOT NULL,
                    reasons_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_alert(
        self,
        source: str,
        risk_card: Dict[str, Any],
        filename: Optional[str] = None,
        spoof_score: Optional[float] = None,
        speaker_matched: Optional[bool] = None,
    ) -> int:
        # Store basename only — never leak full server/user directory paths
        safe_name = Path(filename).name if filename else None
        created_at = datetime.now(timezone.utc).isoformat()
        signals_triggered = risk_card.get("signals_triggered", [])
        reasons = risk_card.get("reasons", [])
        scam_triggered = int("scam_intent" in signals_triggered)
        splice_detected = int(bool(risk_card.get("splice_detected", False)))
        spk_int = None if speaker_matched is None else int(bool(speaker_matched))

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (
                    created_at, source, filename, risk_score, risk_level,
                    spoof_score, speaker_matched, scam_triggered, splice_detected,
                    signals_triggered_json, reasons_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    source,
                    safe_name,
                    int(risk_card.get("risk_score", 0)),
                    str(risk_card.get("risk_level", "LOW")),
                    None if spoof_score is None else float(spoof_score),
                    spk_int,
                    scam_triggered,
                    splice_detected,
                    json.dumps(signals_triggered),
                    json.dumps(reasons),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_alerts(
        self,
        limit: int = 50,
        min_risk_level: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        allowed_levels: Optional[List[str]] = None
        if min_risk_level:
            lvl = min_risk_level.upper()
            if lvl == "HIGH":
                allowed_levels = ["HIGH"]
            elif lvl == "MEDIUM":
                allowed_levels = ["MEDIUM", "HIGH"]
            elif lvl == "LOW":
                allowed_levels = ["LOW", "MEDIUM", "HIGH"]

        query = "SELECT * FROM alerts"
        params: List[Any] = []
        if allowed_levels is not None:
            placeholders = ",".join("?" for _ in allowed_levels)
            query += f" WHERE risk_level IN ({placeholders})"
            params.extend(allowed_levels)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        records: List[Dict[str, Any]] = []
        for row in rows:
            records.append(
                {
                    "id": int(row["id"]),
                    "created_at": row["created_at"],
                    "source": row["source"],
                    "filename": row["filename"],
                    "risk_score": int(row["risk_score"]),
                    "risk_level": row["risk_level"],
                    "spoof_score": row["spoof_score"],
                    "speaker_matched": None
                    if row["speaker_matched"] is None
                    else bool(row["speaker_matched"]),
                    "scam_triggered": bool(row["scam_triggered"]),
                    "splice_detected": bool(row["splice_detected"]),
                    "signals_triggered": json.loads(row["signals_triggered_json"]),
                    "reasons": json.loads(row["reasons_json"]),
                }
            )
        return records

    def clear_alerts(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM alerts")
            conn.commit()
            return int(cur.rowcount)
