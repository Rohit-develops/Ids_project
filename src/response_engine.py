"""
response_engine.py — Phase 3: Automated Response Engine
=========================================================
Receives a PredictionResult from the detection engine and executes
the appropriate automated response:

  Normal traffic  → log only (no action)
  LOW             → log + soft flag
  MEDIUM          → log + add to blocklist
  HIGH/CRITICAL   → log + blocklist + escalation signal

This module is intentionally separated from detection_engine.py because:
  1. Response policy changes without touching inference logic
  2. Escalation logic (repeated offenders) needs its own state
  3. Clean single-responsibility architecture for your report

Used by:
  - simulate.py (Phase 5)
  - backend/main.py (Phase 4)
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional

from detection_engine import PredictionResult

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════
# ResponseAction — what the engine decided
# ══════════════════════════════════════════════
@dataclass
class ResponseAction:
    """
    Structured output from the response engine.
    Passed back to the backend to persist in SQLite and stream to frontend.

    Fields:
      packet_id       — matches PredictionResult.packet_id
      action          — "ALLOW" | "FLAG" | "BLOCK" | "ESCALATE"
      blocked         — True if packet was added to blocklist
      escalated       — True if this packet triggered escalation
      repeated_attack — True if this source has attacked before
      attack_count    — how many times this packet_id has been seen as Attack
      timestamp       — ISO8601 timestamp of the response decision
      message         — human-readable summary for dashboard display
    """
    packet_id:       int
    action:          str
    blocked:         bool
    escalated:       bool
    repeated_attack: bool
    attack_count:    int
    timestamp:       str
    message:         str
    error:           Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ══════════════════════════════════════════════
# ResponseEngine
# ══════════════════════════════════════════════
class ResponseEngine:
    """
    Stateful response engine. Maintains in-memory:
      - blocklist: set of packet_ids that have been blocked
      - attack_counts: how many malicious detections per packet_id
      - escalation_log: packet_ids that triggered escalation

    The blocklist is the source of truth for the simulation loop —
    blocked packets are skipped by simulate.py before even calling
    the detection engine, which is the correct behaviour for a real IDS.

    NOTE: In Phase 4, these in-memory structures are also persisted
    to SQLite so the frontend can query them via REST.
    """

    # Escalation threshold — after this many attacks, escalate
    ESCALATION_THRESHOLD = 3

    def __init__(self):
        self.blocklist:      set  = set()
        self.attack_counts:  dict = defaultdict(int)
        self.escalation_log: set  = set()
        log.info("ResponseEngine initialised")

    def handle(self, result: PredictionResult) -> ResponseAction:
        """
        Main entry point. Takes a PredictionResult and decides the response.

        Decision tree:
          Error result       → ALLOW (can't block based on bad prediction)
          Already blocked    → BLOCK (skip — shouldn't reach here normally)
          Normal traffic     → ALLOW
          LOW severity       → FLAG (log, don't block)
          MEDIUM severity    → BLOCK (add to blocklist)
          HIGH/CRITICAL      → BLOCK + check for ESCALATE

        Returns ResponseAction with full decision record.
        """
        timestamp = datetime.now().isoformat()

        # Guard: error results pass through
        if result.error:
            return ResponseAction(
                packet_id       = result.packet_id,
                action          = "ALLOW",
                blocked         = False,
                escalated       = False,
                repeated_attack = False,
                attack_count    = 0,
                timestamp       = timestamp,
                message         = f"Skipped (engine error): {result.error}",
                error           = result.error
            )

        # Guard: already blocked
        if result.packet_id in self.blocklist:
            return ResponseAction(
                packet_id       = result.packet_id,
                action          = "BLOCK",
                blocked         = True,
                escalated       = False,
                repeated_attack = True,
                attack_count    = self.attack_counts[result.packet_id],
                timestamp       = timestamp,
                message         = f"Packet {result.packet_id} is already blocked"
            )

        # Normal traffic — allow, no action
        if result.label == 0:
            return ResponseAction(
                packet_id       = result.packet_id,
                action          = "ALLOW",
                blocked         = False,
                escalated       = False,
                repeated_attack = False,
                attack_count    = 0,
                timestamp       = timestamp,
                message         = f"Normal traffic — allowed (confidence {result.confidence:.2%})"
            )

        # Attack traffic — determine response level
        self.attack_counts[result.packet_id] += 1
        count    = self.attack_counts[result.packet_id]
        repeated = count > 1

        action    = self._decide_action(result.severity)
        blocked   = action in ("BLOCK", "ESCALATE")
        escalated = False

        if blocked:
            self.blocklist.add(result.packet_id)

        # Escalation check — repeated high-severity attackers
        if (
            result.severity in ("HIGH", "CRITICAL")
            and count >= self.ESCALATION_THRESHOLD
            and result.packet_id not in self.escalation_log
        ):
            escalated = True
            action    = "ESCALATE"
            self.escalation_log.add(result.packet_id)
            log.warning(
                "ESCALATION triggered: packet_id=%d has %d attack detections",
                result.packet_id, count
            )

        message = self._build_message(result, action, count, escalated)

        log.info(
            "Response: pkt=%d | severity=%-8s | action=%-8s | blocked=%s | escalated=%s",
            result.packet_id, result.severity, action, blocked, escalated
        )

        return ResponseAction(
            packet_id       = result.packet_id,
            action          = action,
            blocked         = blocked,
            escalated       = escalated,
            repeated_attack = repeated,
            attack_count    = count,
            timestamp       = timestamp,
            message         = message
        )

    def is_blocked(self, packet_id: int) -> bool:
        """
        Check if a packet_id is on the blocklist.
        Called by simulate.py BEFORE running inference — blocked packets
        are never sent to the model again, saving compute and preventing
        the model from 'un-blocking' a previously blocked source.
        """
        return packet_id in self.blocklist

    def get_blocklist(self) -> list[int]:
        """Return sorted list of all blocked packet IDs."""
        return sorted(self.blocklist)

    def get_stats(self) -> dict:
        """Return current state summary for the /stats endpoint."""
        return {
            "total_blocked":    len(self.blocklist),
            "total_escalated":  len(self.escalation_log),
            "attack_counts":    dict(self.attack_counts),
            "escalated_ids":    sorted(self.escalation_log),
        }

    def reset(self) -> None:
        """
        Reset all state. Called at the start of a fresh simulation run
        so stale blocks from a previous session don't carry over.
        """
        self.blocklist.clear()
        self.attack_counts.clear()
        self.escalation_log.clear()
        log.info("ResponseEngine reset")

    # ──────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────
    def _decide_action(self, severity: str) -> str:
        """
        Map severity to action string.

        LOW    → FLAG   (log it, monitor, don't block — might be FP)
        MEDIUM → BLOCK  (enough confidence to block)
        HIGH   → BLOCK  (block immediately)
        CRITICAL → BLOCK (block + potential escalation check in handle())
        """
        return {
            "LOW":      "FLAG",
            "MEDIUM":   "BLOCK",
            "HIGH":     "BLOCK",
            "CRITICAL": "BLOCK",
        }.get(severity, "ALLOW")

    def _build_message(
        self,
        result: PredictionResult,
        action: str,
        count: int,
        escalated: bool
    ) -> str:
        """Build a human-readable message for the dashboard."""
        base = (
            f"[{action}] Attack detected — "
            f"severity={result.severity} | "
            f"confidence={result.confidence:.2%} | "
            f"detections={count}"
        )
        if escalated:
            base += f" | *** ESCALATED after {count} detections ***"
        if result.shap_top5:
            top_feat = result.shap_top5[0]["feature"]
            base += f" | top_feature={top_feat}"
        return base
