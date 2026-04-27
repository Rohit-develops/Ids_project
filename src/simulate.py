"""
simulate.py — Phase 4/5: Real-Time Simulation Loop
====================================================
Reads packets from the test CSV one at a time, runs them through
the detection + response engines, persists results, and yields
structured dicts for the SSE endpoint to stream to the frontend.

This is a generator function — it yields one result per packet.
The FastAPI SSE endpoint consumes this generator and formats each
yielded dict as a Server-Sent Event.

Why a generator:
  - Memory efficient: never loads the full test CSV into RAM
  - Naturally integrates with FastAPI's StreamingResponse
  - The caller (SSE endpoint) controls pacing via async iteration

Design:
  - Blocked packets are skipped BEFORE inference (response engine check)
  - Running accuracy is computed incrementally (no recompute on each packet)
  - Delay between packets is configurable — set to 0 for benchmarking
"""

import os
import time
import logging
import pandas as pd
from typing import Generator

log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_CSV = os.path.join(BASE_DIR, "data", "UNSW_NB15_testing-set.csv")


def run_simulation(
    engine,
    responder,
    db,
    n_packets:    int   = 200,
    delay:        float = 0.05,
    run_id:       int   = None,
    start_offset: int   = 0,
) -> Generator[dict, None, None]:
    """
    Core simulation generator.

    Args:
        engine       — DetectionEngine instance (Phase 3)
        responder    — ResponseEngine instance (Phase 3)
        db           — database module (Phase 4)
        n_packets    — how many packets to process
        delay        — seconds to sleep between packets (simulates real-time)
        run_id       — current model_run id for DB linkage
        start_offset — row offset into test CSV (for pagination/resuming)

    Yields:
        dict with all fields the frontend needs for one packet event
    """
    if not os.path.exists(TEST_CSV):
        log.error("Test CSV not found: %s", TEST_CSV)
        yield {"error": f"Test CSV not found at {TEST_CSV}"}
        return

    log.info(
        "Starting simulation: n=%d, delay=%.2fs, offset=%d",
        n_packets, delay, start_offset
    )

    # Load only the rows we need — skip_rows makes this memory-efficient
    # for large datasets
    try:
        df = pd.read_csv(
            TEST_CSV,
            skiprows=range(1, start_offset + 1) if start_offset > 0 else None,
            nrows=n_packets
        )
    except Exception as e:
        log.error("Failed to load test CSV: %s", e)
        yield {"error": str(e)}
        return

    if df.empty:
        yield {"error": "Test CSV is empty or offset exceeded dataset size"}
        return

    # Running counters for live accuracy
    total_processed = 0
    total_correct   = 0
    total_attacks   = 0
    total_blocked   = 0

    for idx, row in df.iterrows():
        packet    = row.to_dict()
        packet_id = int(idx) + start_offset

        # ── Skip already-blocked packets ──
        if responder.is_blocked(packet_id):
            yield {
                "type":       "skipped",
                "packet_id":  packet_id,
                "reason":     "already_blocked",
                "timestamp":  pd.Timestamp.now().isoformat(),
            }
            continue

        # ── Run detection ──
        result = engine.predict(packet, packet_id)

        if result.error:
            yield {
                "type":      "error",
                "packet_id": packet_id,
                "error":     result.error,
            }
            continue

        # ── Run response ──
        action = responder.handle(result)

        # ── Persist to DB ──
        db.insert_log(result, action, run_id=run_id)
        if action.blocked:
            db.insert_blocked(result, run_id=run_id)

        # ── Update running counters ──
        total_processed += 1
        if result.is_correct:
            total_correct += 1
        if result.label == 1:
            total_attacks += 1
        if action.blocked:
            total_blocked += 1

        live_accuracy = round(total_correct / total_processed, 4) \
            if total_processed > 0 else 0.0

        # ── Yield structured event for SSE ──
        yield {
            "type":           "packet",
            "packet_id":      result.packet_id,
            "prediction":     result.prediction,
            "label":          result.label,
            "confidence":     result.confidence,
            "attack_prob":    result.attack_prob,
            "severity":       result.severity,
            "actual_label":   result.actual_label,
            "actual":         "Attack" if result.actual_label == 1 else "Normal",
            "is_correct":     result.is_correct,
            "action":         action.action,
            "blocked":        action.blocked,
            "escalated":      action.escalated,
            "message":        action.message,
            "shap_top5":      result.shap_top5,
            "live_accuracy":  live_accuracy,
            "total_processed": total_processed,
            "total_attacks":  total_attacks,
            "total_blocked":  total_blocked,
            "timestamp":      action.timestamp,
        }

        # ── Simulated real-time delay ──
        if delay > 0:
            time.sleep(delay)

    # ── Final summary event ──
    final_accuracy = round(total_correct / total_processed, 4) \
        if total_processed > 0 else 0.0

    summary = {
        "type":             "done",
        "total_processed":  total_processed,
        "total_attacks":    total_attacks,
        "total_blocked":    total_blocked,
        "total_correct":    total_correct,
        "final_accuracy":   final_accuracy,
        "run_id":           run_id,
    }

    # Update DB run record
    if run_id:
        db.complete_run(run_id, {
            "n_packets":  total_processed,
            "n_attacks":  total_attacks,
            "n_blocked":  total_blocked,
            "n_correct":  total_correct,
            "accuracy":   final_accuracy,
        })

    log.info(
        "Simulation complete: processed=%d attacks=%d blocked=%d accuracy=%.4f",
        total_processed, total_attacks, total_blocked, final_accuracy
    )

    yield summary
