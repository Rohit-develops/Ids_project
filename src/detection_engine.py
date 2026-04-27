"""
detection_engine.py — Phase 3: Detection Engine
=================================================
The core inference module. Takes a raw packet (dict), applies the
EXACT same preprocessing pipeline as Phase 1, runs the trained model,
and returns a fully structured PredictionResult.

This module is stateless per call — it loads artifacts once at startup
(singleton pattern) and then processes packets purely functionally.

Used by:
  - simulate.py (Phase 5) — streams packets one by one
  - backend/main.py (Phase 4) — called from FastAPI endpoints

Key design contract:
  Input  → raw dict with same column names as UNSW-NB15 CSV
  Output → PredictionResult dataclass with all fields the backend needs
"""

import os
import pickle
import logging
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Paths — relative to project root
# ──────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
PREPROCESSOR_DIR = os.path.join(BASE_DIR, "preprocessor")
MODELS_DIR       = os.path.join(BASE_DIR, "models")

# ──────────────────────────────────────────────
# Constants — must match Phase 1 exactly
# ──────────────────────────────────────────────
CATEGORICAL_COLS = ["proto", "service", "state"]
LABEL_COL        = "label"
DROP_COLS        = ["id", "attack_cat", "label"]

# Confidence thresholds for severity classification
# These map continuous probability → discrete severity level
# Used by dashboard for colour-coding and alerting
SEVERITY_THRESHOLDS = {
    "CRITICAL": 0.90,   # >= 90% confidence → red, immediate block
    "HIGH":     0.75,   # >= 75%            → orange
    "MEDIUM":   0.55,   # >= 55%            → yellow
    "LOW":      0.50,   # >= 50%            → borderline, log only
}


# ══════════════════════════════════════════════
# PredictionResult — structured output contract
# ══════════════════════════════════════════════
@dataclass
class PredictionResult:
    """
    Fully typed output from the detection engine.
    Every field is JSON-serialisable (no numpy types).

    Fields:
      packet_id       — row index from test set (used as unique key in DB)
      prediction      — "Normal" or "Attack"
      label           — 0 or 1 (integer)
      confidence      — float [0.0, 1.0], probability of the predicted class
      attack_prob     — float [0.0, 1.0], probability of class=1 specifically
      severity        — "NONE" | "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
      actual_label    — ground truth from dataset (0 or 1), for evaluation
      is_correct      — True if prediction matches actual_label
      shap_top5       — list of {feature, importance} for top 5 SHAP features
                        (empty list if SHAP unavailable)
      error           — None on success, error message string on failure
    """
    packet_id:    int
    prediction:   str
    label:        int
    confidence:   float
    attack_prob:  float
    severity:     str
    actual_label: int
    is_correct:   bool
    shap_top5:    list
    error:        Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ══════════════════════════════════════════════
# DetectionEngine — singleton artifact loader
# ══════════════════════════════════════════════
class DetectionEngine:
    """
    Loads all Phase 1 + Phase 2 artifacts once at instantiation.
    After init, predict() is a pure function with no I/O.

    Singleton usage pattern (in main.py):
      engine = DetectionEngine()          # load once at startup
      result = engine.predict(packet, id) # call per packet

    Why singleton: loading pickle files on every request would add
    100-300ms latency per packet. One-time load + in-memory reuse
    is the correct production pattern.
    """

    def __init__(self):
        self._loaded = False
        self.model         = None
        self.scaler        = None
        self.encoders      = {}
        self.feature_cols  = []
        self.shap_explainer = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """
        Load model, scaler, encoders, feature column order.
        Fails loudly if any artifact is missing — better to crash at
        startup than to silently produce wrong predictions.
        """
        log.info("DetectionEngine: loading artifacts...")

        # Model
        model_path = os.path.join(MODELS_DIR, "best_model.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"best_model.pkl not found at {model_path}. "
                "Run train.py (Phase 2) first."
            )
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        log.info("Loaded model from: %s", model_path)

        # Scaler
        scaler_path = os.path.join(PREPROCESSOR_DIR, "scaler.pkl")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(
                f"scaler.pkl not found at {scaler_path}. "
                "Run preprocess.py (Phase 1) first."
            )
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)
        log.info("Loaded scaler from: %s", scaler_path)

        # Encoders
        encoders_path = os.path.join(PREPROCESSOR_DIR, "encoders.pkl")
        if not os.path.exists(encoders_path):
            raise FileNotFoundError(
                f"encoders.pkl not found at {encoders_path}. "
                "Run preprocess.py (Phase 1) first."
            )
        with open(encoders_path, "rb") as f:
            self.encoders = pickle.load(f)
        log.info("Loaded encoders for columns: %s", list(self.encoders.keys()))

        # Feature column order — CRITICAL
        feature_cols_path = os.path.join(PREPROCESSOR_DIR, "feature_columns.pkl")
        if not os.path.exists(feature_cols_path):
            raise FileNotFoundError(
                f"feature_columns.pkl not found at {feature_cols_path}. "
                "Run preprocess.py (Phase 1) first."
            )
        with open(feature_cols_path, "rb") as f:
            self.feature_cols = pickle.load(f)
        log.info("Loaded %d feature columns", len(self.feature_cols))

        # SHAP explainer (optional — graceful degradation if unavailable)
        try:
            import shap
            self.shap_explainer = shap.TreeExplainer(self.model)
            log.info("SHAP TreeExplainer ready")
        except ImportError:
            log.warning("SHAP not installed — per-packet explanations disabled")
            self.shap_explainer = None
        except Exception as e:
            log.warning("SHAP explainer init failed: %s — continuing without", e)
            self.shap_explainer = None

        self._loaded = True
        log.info("DetectionEngine ready")

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────
    def predict(self, packet: dict, packet_id: int) -> PredictionResult:
        """
        Full inference pipeline for a single packet.

        Args:
            packet    — dict with raw feature values (from CSV row)
            packet_id — integer index used as unique key in database

        Returns:
            PredictionResult with all fields populated

        Raises:
            Never raises — all exceptions are caught and returned
            as PredictionResult(error=...) so the simulation loop
            can continue processing subsequent packets.
        """
        if not self._loaded:
            return self._error_result(packet_id, "Engine not loaded")

        try:
            # Step 1: Get actual label for evaluation layer
            actual_label = self._extract_actual_label(packet)

            # Step 2: Preprocess packet into model-ready numpy array
            feature_vector = self._preprocess(packet)

            # Step 3: Model inference
            label_pred  = int(self.model.predict(feature_vector)[0])
            proba       = self.model.predict_proba(feature_vector)[0]
            attack_prob = float(proba[1])
            confidence  = float(proba[label_pred])

            # Step 4: Derived fields
            prediction  = "Attack" if label_pred == 1 else "Normal"
            severity    = self._compute_severity(label_pred, attack_prob)
            is_correct  = (label_pred == actual_label)

            # Step 5: Per-packet SHAP (top 5 features)
            shap_top5 = self._explain(feature_vector)

            return PredictionResult(
                packet_id    = packet_id,
                prediction   = prediction,
                label        = label_pred,
                confidence   = round(confidence, 4),
                attack_prob  = round(attack_prob, 4),
                severity     = severity,
                actual_label = actual_label,
                is_correct   = is_correct,
                shap_top5    = shap_top5,
                error        = None
            )

        except Exception as e:
            log.error("predict() failed for packet_id=%d: %s", packet_id, str(e))
            return self._error_result(packet_id, str(e))

    # ──────────────────────────────────────────
    # Internal preprocessing steps
    # ──────────────────────────────────────────
    def _extract_actual_label(self, packet: dict) -> int:
        """
        Extract ground truth label from the packet dict.
        The label column may or may not be present — handle both cases.
        Evaluation layer requires this; inference does not.
        """
        label_val = packet.get(LABEL_COL, packet.get("Label", None))
        if label_val is None:
            return -1  # unknown — simulation will mark as unverifiable
        try:
            return int(label_val)
        except (ValueError, TypeError):
            return -1

    def _preprocess(self, packet: dict) -> np.ndarray:
        """
        Transform a raw packet dict into a (1, n_features) numpy array
        using the EXACT same pipeline as Phase 1.

        Steps:
          1. Drop label + irrelevant columns
          2. Build ordered feature dict matching feature_columns.pkl
          3. Encode categoricals with saved LabelEncoders
          4. Scale with saved StandardScaler

        CRITICAL: feature order must match training exactly.
        Even one swapped column produces garbage predictions silently.
        """
        # Step 1: Remove columns not used as features
        clean = {
            k: v for k, v in packet.items()
            if k not in DROP_COLS
        }

        # Step 2: Build ordered feature vector
        # If a column is missing from the packet, fill with 0.0
        # (robust to partially-formed packets)
        ordered = {}
        for col in self.feature_cols:
            ordered[col] = clean.get(col, 0.0)

        # Step 3: Encode categoricals in-place
        for col in CATEGORICAL_COLS:
            if col in ordered and col in self.encoders:
                ordered[col] = self._safe_encode(col, ordered[col])

        # Step 4: Convert to numpy array shape (1, n_features)
        values = np.array(
            [float(ordered[col]) for col in self.feature_cols],
            dtype=np.float64
        ).reshape(1, -1)

        # Step 5: Handle any remaining NaN/Inf before scaling
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

        # Step 6: Scale using fitted scaler (transform only — no fit)
        scaled = self.scaler.transform(values)

        return scaled

    def _safe_encode(self, col: str, value) -> int:
        """
        Encode a single categorical value using the fitted LabelEncoder.
        Unseen values (not in training vocabulary) are mapped to
        unknown_idx = len(encoder.classes_) — same logic as Phase 1.
        This prevents KeyError on novel protocol/service/state values.
        """
        encoder = self.encoders[col]
        str_val = str(value)
        known   = set(encoder.classes_)

        if str_val in known:
            return int(encoder.transform([str_val])[0])
        else:
            # Unknown category — use out-of-range index
            return len(encoder.classes_)

    def _compute_severity(self, label: int, attack_prob: float) -> str:
        """
        Map model output to human-readable severity level.

        Normal traffic always returns "NONE".
        Attack traffic is graded by attack_prob confidence:
          >= 0.90 → CRITICAL
          >= 0.75 → HIGH
          >= 0.55 → MEDIUM
          >= 0.50 → LOW

        These thresholds are tunable — in production you'd calibrate
        them using precision-recall tradeoff on validation data.
        """
        if label == 0:
            return "NONE"

        if attack_prob >= SEVERITY_THRESHOLDS["CRITICAL"]:
            return "CRITICAL"
        elif attack_prob >= SEVERITY_THRESHOLDS["HIGH"]:
            return "HIGH"
        elif attack_prob >= SEVERITY_THRESHOLDS["MEDIUM"]:
            return "MEDIUM"
        else:
            return "LOW"

    def _explain(self, feature_vector: np.ndarray) -> list:
        """
        Compute SHAP values for this single packet and return top 5
        most influential features.

        Returns list of dicts: [{feature, importance, direction}, ...]
          - importance = absolute SHAP value (magnitude of influence)
          - direction  = "attack" (positive SHAP) or "normal" (negative SHAP)

        Returns empty list if SHAP explainer is not available.
        This is a graceful degradation — the rest of the pipeline
        continues normally without explanations.
        """
        if self.shap_explainer is None:
            return []

        try:
            import shap
            shap_vals = self.shap_explainer.shap_values(feature_vector)

            # RF returns [class0, class1] — take class 1 (Attack)
            if isinstance(shap_vals, list):
                vals = shap_vals[1][0]
            else:
                vals = shap_vals[0]

            # Pair each feature name with its SHAP value
            pairs = list(zip(self.feature_cols, vals))

            # Sort by absolute importance, take top 5
            top5 = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)[:5]

            return [
                {
                    "feature":    feat,
                    "importance": round(float(abs(val)), 6),
                    "direction":  "attack" if val > 0 else "normal"
                }
                for feat, val in top5
            ]

        except Exception as e:
            log.debug("Per-packet SHAP failed: %s", str(e))
            return []

    def _error_result(self, packet_id: int, error_msg: str) -> PredictionResult:
        """Return a safe error result that won't crash downstream consumers."""
        return PredictionResult(
            packet_id    = packet_id,
            prediction   = "Error",
            label        = -1,
            confidence   = 0.0,
            attack_prob  = 0.0,
            severity     = "NONE",
            actual_label = -1,
            is_correct   = False,
            shap_top5    = [],
            error        = error_msg
        )

    # ──────────────────────────────────────────
    # Utility
    # ──────────────────────────────────────────
    def health_check(self) -> dict:
        """
        Returns engine status. Called by GET /health in the backend.
        """
        return {
            "loaded":          self._loaded,
            "model_type":      type(self.model).__name__ if self.model else None,
            "n_features":      len(self.feature_cols),
            "encoders":        list(self.encoders.keys()),
            "shap_available":  self.shap_explainer is not None,
            "scaler_mean_0":   round(float(self.scaler.mean_[0]), 6) if self.scaler else None,
        }


# ══════════════════════════════════════════════
# Smoke test — run directly to verify engine
# ══════════════════════════════════════════════
if __name__ == "__main__":
    import pandas as pd
    import json

    log.info("Running detection engine smoke test...")

    # Load engine
    engine = DetectionEngine()
    log.info("Health check: %s", json.dumps(engine.health_check(), indent=2))

    # Load one real packet from test set
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_csv = os.path.join(BASE, "data", "UNSW_NB15_testing-set.csv")

    if not os.path.exists(test_csv):
        log.error("Test CSV not found at %s", test_csv)
        log.error("Place the dataset in the data/ folder and retry.")
        exit(1)

    df = pd.read_csv(test_csv, nrows=10)

    log.info("\n--- SMOKE TEST: 10 packets ---")
    correct = 0
    for i, row in df.iterrows():
        packet = row.to_dict()
        result = engine.predict(packet, packet_id=i)

        status = "OK " if result.is_correct else "ERR"
        log.info(
            "[%s] pkt=%3d | actual=%-6s | pred=%-6s | conf=%.3f | severity=%-8s | shap_top=%s",
            status,
            i,
            "Attack" if result.actual_label == 1 else "Normal",
            result.prediction,
            result.confidence,
            result.severity,
            result.shap_top5[0]["feature"] if result.shap_top5 else "N/A"
        )
        if result.is_correct:
            correct += 1

    log.info("Smoke test accuracy: %d/10", correct)
    log.info("Detection engine Phase 3 COMPLETE")
