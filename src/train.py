"""
train.py — Phase 2: Model Training, Evaluation & Comparison
=============================================================
Loads Phase 1 artifacts → Trains RF + XGBoost → Evaluates both →
Selects best by F1 → Runs SHAP → Saves everything

Outputs:
  models/best_model.pkl          ← winning model (used by detection engine)
  models/rf_model.pkl            ← Random Forest (always saved)
  models/xgb_model.pkl           ← XGBoost (always saved)
  models/model_meta.json         ← which model won, why, training timestamp
  reports/evaluation_report.json ← full metrics for both models

Run:
  python train.py
"""

import os
import json
import pickle
import logging
import numpy as np
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix,
    classification_report
)

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    logging.warning("XGBoost not installed. Only Random Forest will be trained.")
    logging.warning("Install with: pip install xgboost")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("SHAP not installed. Explainability will be skipped.")
    logging.warning("Install with: pip install shap")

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
# Paths
# ──────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
SAVED_DATA_DIR   = os.path.join(BASE_DIR, "saved_data")
PREPROCESSOR_DIR = os.path.join(BASE_DIR, "preprocessor")
MODELS_DIR       = os.path.join(BASE_DIR, "models")
REPORTS_DIR      = os.path.join(BASE_DIR, "reports")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


# ══════════════════════════════════════════════
# Step 1 — Load Phase 1 artifacts
# ══════════════════════════════════════════════
def load_data() -> tuple:
    """
    Load preprocessed arrays and feature column names saved by Phase 1.
    Validates shapes before returning.
    """
    log.info("Loading preprocessed data from: %s", SAVED_DATA_DIR)

    X_train = np.load(os.path.join(SAVED_DATA_DIR, "X_train.npy"))
    X_test  = np.load(os.path.join(SAVED_DATA_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(SAVED_DATA_DIR, "y_train.npy"))
    y_test  = np.load(os.path.join(SAVED_DATA_DIR, "y_test.npy"))

    feature_cols_path = os.path.join(PREPROCESSOR_DIR, "feature_columns.pkl")
    with open(feature_cols_path, "rb") as f:
        feature_cols = pickle.load(f)

    log.info("X_train: %s | X_test: %s", X_train.shape, X_test.shape)
    log.info("y_train distribution → 0: %d, 1: %d",
             (y_train == 0).sum(), (y_train == 1).sum())
    log.info("y_test distribution  → 0: %d, 1: %d",
             (y_test == 0).sum(), (y_test == 1).sum())

    assert X_train.shape[1] == X_test.shape[1], "Feature count mismatch"
    assert len(feature_cols) == X_train.shape[1], "Feature columns count mismatch"

    return X_train, X_test, y_train, y_test, feature_cols


# ══════════════════════════════════════════════
# Step 2 — Build model configs
# ══════════════════════════════════════════════
def get_model_configs() -> dict:
    """
    Return all models to train with their hyperparameters.

    RF hyperparameters rationale:
      n_estimators=200  — enough trees for stable variance reduction
      max_depth=20      — deep enough for complex patterns, not unlimited
      min_samples_leaf=2 — slight smoothing to reduce overfitting
      class_weight='balanced' — UNSW-NB15 is imbalanced; this reweights
      n_jobs=-1         — parallelise across all cores

    XGBoost hyperparameters rationale:
      n_estimators=300  — gradient boosting benefits from more rounds
      max_depth=6       — standard starting depth for tabular data
      learning_rate=0.1 — conservative; prevents overshooting
      scale_pos_weight  — equivalent to class_weight for imbalanced sets
      tree_method='hist' — fast histogram-based algorithm
      eval_metric='logloss' — suppress default verbosity
    """
    configs = {
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    if XGB_AVAILABLE:
        configs["xgboost"] = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=1,   # will be set dynamically below
            use_label_encoder=False,
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1
        )

    return configs


# ══════════════════════════════════════════════
# Step 3 — Train all models
# ══════════════════════════════════════════════
def train_models(
    configs: dict,
    X_train: np.ndarray,
    y_train: np.ndarray
) -> dict:
    """
    Train every model in configs. Times each training run.
    For XGBoost, dynamically sets scale_pos_weight from class ratio.
    """
    trained = {}

    # Compute class imbalance ratio for XGBoost
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    imbalance_ratio = neg / pos if pos > 0 else 1.0
    log.info("Class imbalance ratio (neg/pos): %.2f", imbalance_ratio)

    for name, model in configs.items():
        log.info("Training %s ...", name)

        # Set dynamic scale_pos_weight for XGBoost
        if name == "xgboost" and XGB_AVAILABLE:
            model.set_params(scale_pos_weight=imbalance_ratio)

        start = datetime.now()
        model.fit(X_train, y_train)
        elapsed = (datetime.now() - start).total_seconds()

        log.info("%s trained in %.1f seconds", name, elapsed)
        trained[name] = {"model": model, "train_time_sec": round(elapsed, 2)}

    return trained


# ══════════════════════════════════════════════
# Step 4 — Evaluate a single model
# ══════════════════════════════════════════════
def evaluate_model(
    name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> dict:
    """
    Full evaluation suite for one model.

    Metrics:
      accuracy    — overall correct classifications
      precision   — of predicted attacks, how many were real attacks
      recall      — of real attacks, how many did we catch (critical for IDS)
      f1_score    — harmonic mean of precision + recall (primary selection metric)
      roc_auc     — area under ROC curve (threshold-independent)
      confusion_matrix — TP, FP, FN, TN breakdown

    NOTE: For an IDS, recall is the most operationally important metric —
    missing a real attack (FN) is worse than a false alarm (FP).
    We use F1 as the selection metric to balance both concerns.
    """
    log.info("Evaluating %s ...", name)

    y_pred     = model.predict(X_test)
    y_proba    = model.predict_proba(X_test)[:, 1]

    acc        = accuracy_score(y_test, y_pred)
    precision  = precision_score(y_test, y_pred, zero_division=0)
    recall     = recall_score(y_test, y_pred, zero_division=0)
    f1         = f1_score(y_test, y_pred, zero_division=0)
    auc        = roc_auc_score(y_test, y_proba)
    cm         = confusion_matrix(y_test, y_pred).tolist()
    report_str = classification_report(y_test, y_pred,
                                       target_names=["Normal", "Attack"])

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "model_name":       name,
        "accuracy":         round(float(acc), 4),
        "precision":        round(float(precision), 4),
        "recall":           round(float(recall), 4),
        "f1_score":         round(float(f1), 4),
        "roc_auc":          round(float(auc), 4),
        "confusion_matrix": cm,
        "true_positives":   int(tp),
        "true_negatives":   int(tn),
        "false_positives":  int(fp),
        "false_negatives":  int(fn),
        "classification_report": report_str
    }

    log.info(
        "%s → Acc: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f | AUC: %.4f",
        name, acc, precision, recall, f1, auc
    )
    log.info("Confusion Matrix:\n  TP=%d FP=%d\n  FN=%d TN=%d", tp, fp, fn, tn)

    return metrics


# ══════════════════════════════════════════════
# Step 5 — Select best model
# ══════════════════════════════════════════════
def select_best_model(
    trained: dict,
    all_metrics: dict
) -> tuple[str, object]:
    """
    Compare all trained models by F1 score on test set.
    Returns (best_model_name, best_model_object).

    F1 is chosen over accuracy because UNSW-NB15 is imbalanced —
    a model predicting 'Normal' for everything would score ~87% accuracy
    but F1 would correctly penalise it.
    """
    best_name  = max(all_metrics, key=lambda k: all_metrics[k]["f1_score"])
    best_model = trained[best_name]["model"]

    log.info("=" * 50)
    log.info("MODEL COMPARISON SUMMARY")
    log.info("=" * 50)
    for name, metrics in all_metrics.items():
        marker = " ← BEST" if name == best_name else ""
        log.info(
            "  %s: F1=%.4f | AUC=%.4f | Recall=%.4f%s",
            name, metrics["f1_score"], metrics["roc_auc"], metrics["recall"], marker
        )
    log.info("=" * 50)
    log.info("Selected: %s", best_name)

    return best_name, best_model


# ══════════════════════════════════════════════
# Step 6 — SHAP explainability
# ══════════════════════════════════════════════
def run_shap_analysis(
    model,
    model_name: str,
    X_test: np.ndarray,
    feature_cols: list[str],
    n_samples: int = 500
) -> dict:
    """
    Compute SHAP values for the best model.

    Uses a background sample (n_samples) for efficiency — computing
    exact SHAP on the full test set takes too long for RF/XGB at scale.

    Returns:
      mean_abs_shap: list of {feature, importance} sorted descending
      top_10:        the 10 most important features

    These values are stored in model_meta.json and served by the backend
    to the dashboard's feature importance chart.

    SHAP interpretation:
      - Positive SHAP value → pushes prediction toward Attack (class 1)
      - Negative SHAP value → pushes prediction toward Normal (class 0)
      - Mean |SHAP| → average magnitude of influence regardless of direction
    """
    if not SHAP_AVAILABLE:
        log.warning("SHAP not available — skipping explainability")
        return {}

    log.info("Running SHAP analysis on %d samples ...", n_samples)

    # Sample a subset for speed
    idx = np.random.choice(len(X_test), min(n_samples, len(X_test)), replace=False)
    X_sample = X_test[idx]

    try:
        if model_name == "random_forest":
            explainer   = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
            # RF returns [class0_shap, class1_shap] — take class 1 (Attack)
            if isinstance(shap_values, list):
                shap_vals = shap_values[1]
            else:
                shap_vals = shap_values
        else:
            # XGBoost — single output for binary classification
            explainer   = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
            shap_vals   = shap_values

        # Mean absolute SHAP per feature
        mean_abs = np.abs(shap_vals).mean(axis=0)
        importance_pairs = sorted(
            zip(feature_cols, mean_abs.tolist()),
            key=lambda x: x[1],
            reverse=True
        )

        result = {
            "method":       "SHAP TreeExplainer",
            "n_samples":    n_samples,
            "mean_abs_shap": [
                {"feature": f, "importance": round(v, 6)}
                for f, v in importance_pairs
            ],
            "top_10": [
                {"feature": f, "importance": round(v, 6)}
                for f, v in importance_pairs[:10]
            ]
        }

        log.info("Top 10 most important features:")
        for i, item in enumerate(result["top_10"], 1):
            log.info("  %2d. %-25s %.6f", i, item["feature"], item["importance"])

        return result

    except Exception as e:
        log.error("SHAP analysis failed: %s", str(e))
        return {"error": str(e)}


# ══════════════════════════════════════════════
# Step 7 — Save all artifacts
# ══════════════════════════════════════════════
def save_artifacts(
    trained: dict,
    best_name: str,
    best_model,
    all_metrics: dict,
    shap_result: dict,
    feature_cols: list[str]
) -> None:
    """
    Persist models and metadata. Three categories of outputs:

    1. Model binaries (.pkl)
       - best_model.pkl  → used by detection engine (Phase 3)
       - rf_model.pkl    → always saved for reference
       - xgb_model.pkl   → always saved for reference

    2. model_meta.json → consumed by backend + dashboard
       Contains: which model won, metrics summary, SHAP top features,
       training timestamp, feature column order

    3. evaluation_report.json → full metrics for both models
       Used in your project report and viva demo
    """
    timestamp = datetime.now().isoformat()

    # Save individual model binaries
    for name, entry in trained.items():
        model_path = os.path.join(MODELS_DIR, f"{name}_model.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(entry["model"], f)
        log.info("Saved %s to: %s", name, model_path)

    # Save best model with canonical name (detection engine always loads this)
    best_path = os.path.join(MODELS_DIR, "best_model.pkl")
    with open(best_path, "wb") as f:
        pickle.dump(best_model, f)
    log.info("Saved best model (%s) to: %s", best_name, best_path)

    # Build model_meta.json
    meta = {
        "best_model":       best_name,
        "best_model_path":  "models/best_model.pkl",
        "trained_at":       timestamp,
        "feature_columns":  feature_cols,
        "n_features":       len(feature_cols),
        "models_compared":  list(trained.keys()),
        "metrics_summary": {
            name: {
                "f1_score":  all_metrics[name]["f1_score"],
                "accuracy":  all_metrics[name]["accuracy"],
                "recall":    all_metrics[name]["recall"],
                "roc_auc":   all_metrics[name]["roc_auc"],
            }
            for name in all_metrics
        },
        "shap": shap_result,
        "train_times": {
            name: entry["train_time_sec"]
            for name, entry in trained.items()
        }
    }

    meta_path = os.path.join(MODELS_DIR, "model_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info("Saved model_meta.json to: %s", meta_path)

    # Full evaluation report
    report = {
        "generated_at": timestamp,
        "models":       all_metrics
    }
    report_path = os.path.join(REPORTS_DIR, "evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info("Saved evaluation_report.json to: %s", report_path)


# ══════════════════════════════════════════════
# Step 8 — Print final summary
# ══════════════════════════════════════════════
def print_summary(best_name: str, all_metrics: dict) -> None:
    log.info("")
    log.info("╔══════════════════════════════════════╗")
    log.info("║         PHASE 2 COMPLETE             ║")
    log.info("╠══════════════════════════════════════╣")
    m = all_metrics[best_name]
    log.info("║  Best model   : %-20s ║", best_name)
    log.info("║  Accuracy     : %-20s ║", f"{m['accuracy']:.4f}")
    log.info("║  Precision    : %-20s ║", f"{m['precision']:.4f}")
    log.info("║  Recall       : %-20s ║", f"{m['recall']:.4f}")
    log.info("║  F1 Score     : %-20s ║", f"{m['f1_score']:.4f}")
    log.info("║  ROC-AUC      : %-20s ║", f"{m['roc_auc']:.4f}")
    log.info("║  True Pos     : %-20s ║", m['true_positives'])
    log.info("║  False Neg    : %-20s ║", m['false_negatives'])
    log.info("╚══════════════════════════════════════╝")
    log.info("Ready for Phase 3 (Detection Engine).")


# ══════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════
def run_training() -> None:
    log.info("Starting Phase 2: Model Training Pipeline")

    # 1. Load data
    X_train, X_test, y_train, y_test, feature_cols = load_data()

    # 2. Get model configs
    configs = get_model_configs()
    log.info("Models to train: %s", list(configs.keys()))

    # 3. Train
    trained = train_models(configs, X_train, y_train)

    # 4. Evaluate all models
    all_metrics = {}
    for name, entry in trained.items():
        metrics = evaluate_model(name, entry["model"], X_test, y_test)
        all_metrics[name] = {**metrics, "train_time_sec": entry["train_time_sec"]}

    # 5. Select best
    best_name, best_model = select_best_model(trained, all_metrics)

    # 6. SHAP on best model
    shap_result = run_shap_analysis(
        best_model, best_name, X_test, feature_cols, n_samples=500
    )

    # 7. Save
    save_artifacts(trained, best_name, best_model, all_metrics, shap_result, feature_cols)

    # 8. Summary
    print_summary(best_name, all_metrics)


if __name__ == "__main__":
    run_training()
