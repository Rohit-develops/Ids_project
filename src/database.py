"""
database.py — Phase 4: SQLite Database Layer
=============================================
Manages all persistence for the IDS system.

Schema:
  logs        — every processed packet (attack + normal)
  blocked     — packets added to the blocklist by the response engine
  model_runs  — metadata for each simulation run (for audit trail)

Design decisions:
  - WAL mode: allows concurrent reads during writes (important for SSE
    streaming + REST polling happening simultaneously)
  - Single connection per thread via threading.local() — SQLite is not
    thread-safe with shared connections
  - All functions return plain dicts/lists — no ORM, no leaky abstractions
  - Explicit column names in every INSERT — never rely on positional order

Used by:
  backend/main.py — all endpoints write/read through this module
"""

import os
import sqlite3
import logging
import threading
from datetime import datetime
from typing import Optional

log = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Path
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH  = os.path.join(BASE_DIR, "ids.db")

# Thread-local storage for connections
_local = threading.local()


# ══════════════════════════════════════════════
# Connection management
# ══════════════════════════════════════════════
def get_connection() -> sqlite3.Connection:
    """
    Return a thread-local SQLite connection.
    Creates a new connection if none exists for this thread.

    row_factory = sqlite3.Row lets us access columns by name:
      row["packet_id"]  instead of  row[0]
    This prevents silent column-order bugs when schema evolves.
    """
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _local.conn.row_factory = sqlite3.Row
        # WAL mode: readers don't block writers, writers don't block readers
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA foreign_keys=ON")
    return _local.conn


def close_connection() -> None:
    """Close and discard this thread's connection."""
    if hasattr(_local, "conn") and _local.conn:
        _local.conn.close()
        _local.conn = None


# ══════════════════════════════════════════════
# Schema initialisation
# ══════════════════════════════════════════════
def init_db() -> None:
    """
    Create all tables if they don't exist.
    Safe to call multiple times (idempotent).
    Called once at FastAPI startup.

    Tables:
      logs       — full record of every processed packet
      blocked    — packets the response engine blocked
      model_runs — one row per simulation session
    """
    conn = get_connection()
    cursor = conn.cursor()

    # logs: every packet prediction, win or lose
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            packet_id     INTEGER NOT NULL,
            prediction    TEXT    NOT NULL,          -- 'Normal' or 'Attack'
            label         INTEGER NOT NULL,          -- 0 or 1
            confidence    REAL    NOT NULL,          -- model confidence [0,1]
            attack_prob   REAL    NOT NULL,          -- P(class=Attack)
            severity      TEXT    NOT NULL,          -- NONE/LOW/MEDIUM/HIGH/CRITICAL
            actual_label  INTEGER NOT NULL,          -- ground truth from dataset
            is_correct    INTEGER NOT NULL,          -- 1=correct, 0=wrong
            action        TEXT    NOT NULL,          -- ALLOW/FLAG/BLOCK/ESCALATE
            escalated     INTEGER NOT NULL DEFAULT 0,
            shap_top1     TEXT,                      -- top SHAP feature name
            timestamp     TEXT    NOT NULL,
            run_id        INTEGER
        )
    """)

    # blocked: minimal table — packet_id + when + why
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS blocked (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            packet_id     INTEGER NOT NULL UNIQUE,   -- one row per blocked ID
            severity      TEXT    NOT NULL,
            confidence    REAL    NOT NULL,
            blocked_at    TEXT    NOT NULL,
            run_id        INTEGER
        )
    """)

    # model_runs: audit trail for each simulation session
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_runs (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at    TEXT    NOT NULL,
            completed_at  TEXT,
            n_packets     INTEGER DEFAULT 0,
            n_attacks     INTEGER DEFAULT 0,
            n_blocked     INTEGER DEFAULT 0,
            n_correct     INTEGER DEFAULT 0,
            accuracy      REAL,
            status        TEXT    DEFAULT 'running'  -- running/completed/error
        )
    """)

    # Indexes for common query patterns
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_logs_packet_id
        ON logs(packet_id)
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_logs_prediction
        ON logs(prediction)
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_logs_timestamp
        ON logs(timestamp)
    """)

    conn.commit()
    log.info("Database initialised at: %s", DB_PATH)


# ══════════════════════════════════════════════
# Run management
# ══════════════════════════════════════════════
def start_run() -> int:
    """
    Insert a new model_run row and return its id.
    Called at the start of each /simulate invocation.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO model_runs (started_at, status) VALUES (?, ?)",
        (datetime.now().isoformat(), "running")
    )
    conn.commit()
    run_id = cursor.lastrowid
    log.info("Started run_id=%d", run_id)
    return run_id


def complete_run(run_id: int, stats: dict) -> None:
    """
    Update the model_run row with final statistics.
    Called when the simulation loop finishes.
    """
    conn = get_connection()
    conn.execute("""
        UPDATE model_runs
        SET completed_at = ?,
            n_packets    = ?,
            n_attacks    = ?,
            n_blocked    = ?,
            n_correct    = ?,
            accuracy     = ?,
            status       = 'completed'
        WHERE id = ?
    """, (
        datetime.now().isoformat(),
        stats.get("n_packets", 0),
        stats.get("n_attacks", 0),
        stats.get("n_blocked", 0),
        stats.get("n_correct", 0),
        stats.get("accuracy", 0.0),
        run_id
    ))
    conn.commit()
    log.info("Completed run_id=%d | stats=%s", run_id, stats)


# ══════════════════════════════════════════════
# Write operations
# ══════════════════════════════════════════════
def insert_log(
    prediction_result,   # PredictionResult dataclass
    response_action,     # ResponseAction dataclass
    run_id: Optional[int] = None
) -> int:
    """
    Insert one processed packet into the logs table.
    Extracts the top SHAP feature name for quick display without
    deserialising the full shap_top5 list every query.

    Returns the inserted row id.
    """
    shap_top1 = None
    if prediction_result.shap_top5:
        shap_top1 = prediction_result.shap_top5[0]["feature"]

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO logs (
            packet_id, prediction, label, confidence, attack_prob,
            severity, actual_label, is_correct, action, escalated,
            shap_top1, timestamp, run_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        prediction_result.packet_id,
        prediction_result.prediction,
        prediction_result.label,
        prediction_result.confidence,
        prediction_result.attack_prob,
        prediction_result.severity,
        prediction_result.actual_label,
        int(prediction_result.is_correct),
        response_action.action,
        int(response_action.escalated),
        shap_top1,
        response_action.timestamp,
        run_id
    ))
    conn.commit()
    return cursor.lastrowid


def insert_blocked(
    prediction_result,
    run_id: Optional[int] = None
) -> None:
    """
    Insert a packet_id into the blocked table.
    Uses INSERT OR IGNORE — safe to call multiple times for same packet.
    """
    conn = get_connection()
    conn.execute("""
        INSERT OR IGNORE INTO blocked (packet_id, severity, confidence, blocked_at, run_id)
        VALUES (?, ?, ?, ?, ?)
    """, (
        prediction_result.packet_id,
        prediction_result.severity,
        prediction_result.confidence,
        datetime.now().isoformat(),
        run_id
    ))
    conn.commit()


# ══════════════════════════════════════════════
# Read operations
# ══════════════════════════════════════════════
def get_logs(
    limit: int = 100,
    offset: int = 0,
    prediction_filter: Optional[str] = None
) -> list[dict]:
    """
    Return recent log entries, newest first.
    Supports optional filter by prediction type ('Attack' or 'Normal').
    """
    conn = get_connection()

    if prediction_filter:
        rows = conn.execute("""
            SELECT * FROM logs
            WHERE prediction = ?
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """, (prediction_filter, limit, offset)).fetchall()
    else:
        rows = conn.execute("""
            SELECT * FROM logs
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """, (limit, offset)).fetchall()

    return [dict(row) for row in rows]


def get_blocked(limit: int = 500) -> list[dict]:
    """Return all blocked packet records, most recently blocked first."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT * FROM blocked
        ORDER BY id DESC
        LIMIT ?
    """, (limit,)).fetchall()
    return [dict(row) for row in rows]


def get_stats() -> dict:
    """
    Aggregate statistics across all logs.
    Used by the /stats endpoint and dashboard summary cards.
    """
    conn = get_connection()

    total     = conn.execute("SELECT COUNT(*) FROM logs").fetchone()[0]
    attacks   = conn.execute("SELECT COUNT(*) FROM logs WHERE label=1").fetchone()[0]
    normal    = conn.execute("SELECT COUNT(*) FROM logs WHERE label=0").fetchone()[0]
    correct   = conn.execute("SELECT COUNT(*) FROM logs WHERE is_correct=1").fetchone()[0]
    blocked   = conn.execute("SELECT COUNT(*) FROM blocked").fetchone()[0]
    escalated = conn.execute("SELECT COUNT(*) FROM logs WHERE escalated=1").fetchone()[0]

    accuracy  = round(correct / total, 4) if total > 0 else 0.0

    severity_counts = {}
    for sev in ("NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"):
        count = conn.execute(
            "SELECT COUNT(*) FROM logs WHERE severity=?", (sev,)
        ).fetchone()[0]
        severity_counts[sev] = count

    return {
        "total_packets":   total,
        "total_attacks":   attacks,
        "total_normal":    normal,
        "total_blocked":   blocked,
        "total_escalated": escalated,
        "correct":         correct,
        "accuracy":        accuracy,
        "severity_counts": severity_counts,
    }


def get_recent_attacks(limit: int = 20) -> list[dict]:
    """Return the most recent attack log entries for the live feed."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT * FROM logs
        WHERE prediction = 'Attack'
        ORDER BY id DESC
        LIMIT ?
    """, (limit,)).fetchall()
    return [dict(row) for row in rows]


def clear_all(run_id: Optional[int] = None) -> None:
    """
    Clear logs and blocked tables for a fresh simulation run.
    Optionally scoped to a specific run_id.
    Called at the start of /simulate if reset=true param is passed.
    """
    conn = get_connection()
    if run_id:
        conn.execute("DELETE FROM logs WHERE run_id=?", (run_id,))
        conn.execute("DELETE FROM blocked WHERE run_id=?", (run_id,))
    else:
        conn.execute("DELETE FROM logs")
        conn.execute("DELETE FROM blocked")
    conn.commit()
    log.info("Database cleared (run_id=%s)", run_id)
