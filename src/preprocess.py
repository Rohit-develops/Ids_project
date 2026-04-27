"""
preprocess.py — Phase 1: Data Preprocessing Pipeline
======================================================
UNSW-NB15 Dataset → Cleaned, Encoded, Scaled, Split arrays

Outputs (saved to disk):
  saved_data/X_train.npy
  saved_data/X_test.npy
  saved_data/y_train.npy
  saved_data/y_test.npy
  preprocessor/scaler.pkl
  preprocessor/encoders.pkl
  preprocessor/feature_columns.pkl   ← column order, critical for inference

Run:
  python preprocess.py
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils import shuffle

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
# Paths — adjust if your layout differs
# ──────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(os.path.dirname(BASE_DIR), "data")
SAVED_DATA_DIR  = os.path.join(BASE_DIR, "saved_data")
PREPROCESSOR_DIR = os.path.join(BASE_DIR, "preprocessor")

TRAIN_CSV = os.path.join(DATA_DIR, "UNSW_NB15_training-set.csv")
TEST_CSV  = os.path.join(DATA_DIR, "UNSW_NB15_testing-set.csv")

os.makedirs(SAVED_DATA_DIR, exist_ok=True)
os.makedirs(PREPROCESSOR_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

# Columns to drop before any processing
# 'id'         → arbitrary row identifier, no signal
# 'attack_cat' → multi-class label; we use binary 'label' only
DROP_COLS = ["id", "attack_cat"]

# Categorical features that need label encoding
CATEGORICAL_COLS = ["proto", "service", "state"]

# Binary target column
LABEL_COL = "label"


# ══════════════════════════════════════════════
# Step 1 — Load raw CSVs
# ══════════════════════════════════════════════
def load_data(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the UNSW-NB15 pre-split train and test CSVs.
    UNSW-NB15 provides dedicated train/test files — we honour that split
    instead of re-splitting, to stay faithful to the benchmark protocol.
    """
    log.info("Loading training data from: %s", train_path)
    train_df = pd.read_csv(train_path)
    log.info("Training set shape: %s", train_df.shape)

    log.info("Loading test data from: %s", test_path)
    test_df = pd.read_csv(test_path)
    log.info("Test set shape: %s", test_df.shape)

    return train_df, test_df


# ══════════════════════════════════════════════
# Step 2 — Drop unnecessary columns
# ══════════════════════════════════════════════
def drop_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Drop columns that carry no predictive value for binary classification.
    Only drops columns that actually exist (safe for partial datasets).
    """
    existing = [c for c in cols if c in df.columns]
    dropped  = [c for c in cols if c not in df.columns]
    if dropped:
        log.warning("Columns not found (skipped): %s", dropped)
    df = df.drop(columns=existing)
    log.info("Dropped columns: %s | Remaining: %d", existing, df.shape[1])
    return df


# ══════════════════════════════════════════════
# Step 3 — Handle missing / infinite values
# ══════════════════════════════════════════════
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace infinities with NaN, then fill NaN with column median (numerical)
    or mode (categorical).  UNSW-NB15 is fairly clean but this guard is
    essential for production robustness.
    """
    # Replace inf/-inf silently
    df = df.replace([np.inf, -np.inf], np.nan)

    nan_count = df.isna().sum().sum()
    if nan_count > 0:
        log.warning("Found %d NaN values — imputing", nan_count)

    for col in df.columns:
        if col == LABEL_COL:
            continue
        if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


# ══════════════════════════════════════════════
# Step 4 — Encode categorical features
# ══════════════════════════════════════════════
def encode_categoricals(
    train_df: pd.DataFrame,
    test_df:  pd.DataFrame,
    cat_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Fit LabelEncoders on TRAINING data only, then transform both sets.

    CRITICAL: Encoders are fit on train only.  Unseen categories in test
    are mapped to a dedicated 'unknown' bucket (index = len(classes_)).
    This prevents silent errors during inference on real packets.

    Returns:
        train_df, test_df with encoded columns
        encoders dict: { col_name → fitted LabelEncoder }
    """
    encoders = {}

    for col in cat_cols:
        if col not in train_df.columns:
            log.warning("Categorical column '%s' not found — skipping", col)
            continue

        le = LabelEncoder()

        # Fit only on training data
        le.fit(train_df[col].astype(str))

        # Transform train
        train_df[col] = le.transform(train_df[col].astype(str))

        # Transform test — handle unseen labels gracefully
        def safe_transform(series, encoder):
            known = set(encoder.classes_)
            unknown_idx = len(encoder.classes_)   # one past the last known class
            mapped = series.astype(str).map(
                lambda x: encoder.transform([x])[0] if x in known else unknown_idx
            )
            return mapped

        test_df[col] = safe_transform(test_df[col], le)

        encoders[col] = le
        log.info(
            "Encoded '%s': %d unique classes (train) | unknown_idx=%d",
            col, len(le.classes_), len(le.classes_)
        )

    return train_df, test_df, encoders


# ══════════════════════════════════════════════
# Step 5 — Split features / labels
# ══════════════════════════════════════════════
def split_features_labels(
    train_df: pd.DataFrame,
    test_df:  pd.DataFrame,
    label_col: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Separate feature matrix from binary target.
    Both train and test must have the same feature columns in the same order.
    """
    assert label_col in train_df.columns, f"Label column '{label_col}' not in train"
    assert label_col in test_df.columns,  f"Label column '{label_col}' not in test"

    feature_cols = [c for c in train_df.columns if c != label_col]

    X_train = train_df[feature_cols]
    X_test  = test_df[feature_cols]
    y_train = train_df[label_col]
    y_test  = test_df[label_col]

    log.info("Feature columns (%d): %s", len(feature_cols), feature_cols)
    log.info(
        "Train label distribution:\n%s",
        y_train.value_counts().to_string()
    )
    log.info(
        "Test label distribution:\n%s",
        y_test.value_counts().to_string()
    )

    return X_train, X_test, y_train, y_test, feature_cols


# ══════════════════════════════════════════════
# Step 6 — Scale numerical features
# ══════════════════════════════════════════════
def scale_features(
    X_train: pd.DataFrame,
    X_test:  pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit StandardScaler on X_train ONLY.
    Transform both X_train and X_test with the same fitted scaler.

    StandardScaler: z = (x - mean) / std
    - Fit on train → mean and std computed from train distribution only
    - Applied to test → no data leakage

    Returns numpy arrays (model-ready).
    """
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    log.info(
        "Scaling complete | X_train: %s | X_test: %s",
        X_train_scaled.shape, X_test_scaled.shape
    )
    log.info(
        "Scaler mean (first 5 features): %s",
        np.round(scaler.mean_[:5], 4)
    )

    return X_train_scaled, X_test_scaled, scaler


# ══════════════════════════════════════════════
# Step 7 — Save all artifacts
# ══════════════════════════════════════════════
def save_artifacts(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray,
    scaler:  StandardScaler,
    encoders: dict,
    feature_cols: list[str]
) -> None:
    """
    Persist all outputs needed by the training and detection engine stages.

    Saved:
      saved_data/X_train.npy       — scaled training features
      saved_data/X_test.npy        — scaled test features
      saved_data/y_train.npy       — training labels
      saved_data/y_test.npy        — test labels
      preprocessor/scaler.pkl      — fitted StandardScaler
      preprocessor/encoders.pkl    — fitted LabelEncoders per categorical col
      preprocessor/feature_columns.pkl — ordered list of feature names
    """
    # NumPy arrays
    np.save(os.path.join(SAVED_DATA_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(SAVED_DATA_DIR, "X_test.npy"),  X_test)
    np.save(os.path.join(SAVED_DATA_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(SAVED_DATA_DIR, "y_test.npy"),  y_test)
    log.info("Saved .npy arrays to: %s", SAVED_DATA_DIR)

    # Scaler
    scaler_path = os.path.join(PREPROCESSOR_DIR, "scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    log.info("Saved scaler to: %s", scaler_path)

    # Encoders
    encoders_path = os.path.join(PREPROCESSOR_DIR, "encoders.pkl")
    with open(encoders_path, "wb") as f:
        pickle.dump(encoders, f)
    log.info("Saved encoders to: %s", encoders_path)

    # Feature column order — CRITICAL for detection engine consistency
    feature_cols_path = os.path.join(PREPROCESSOR_DIR, "feature_columns.pkl")
    with open(feature_cols_path, "wb") as f:
        pickle.dump(feature_cols, f)
    log.info("Saved feature column order to: %s", feature_cols_path)


# ══════════════════════════════════════════════
# Step 8 — Validation report
# ══════════════════════════════════════════════
def validate_outputs(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray
) -> None:
    """
    Sanity-check all outputs before handing off to Phase 2.
    Fails loudly if anything is wrong.
    """
    log.info("=" * 50)
    log.info("VALIDATION REPORT")
    log.info("=" * 50)

    assert X_train.shape[1] == X_test.shape[1], \
        f"Feature mismatch: train={X_train.shape[1]}, test={X_test.shape[1]}"

    assert not np.isnan(X_train).any(), "NaN found in X_train after scaling"
    assert not np.isnan(X_test).any(),  "NaN found in X_test after scaling"
    assert not np.isinf(X_train).any(), "Inf found in X_train after scaling"
    assert not np.isinf(X_test).any(),  "Inf found in X_test after scaling"

    assert set(np.unique(y_train)).issubset({0, 1}), \
        f"y_train contains labels other than 0/1: {np.unique(y_train)}"
    assert set(np.unique(y_test)).issubset({0, 1}), \
        f"y_test contains labels other than 0/1: {np.unique(y_test)}"

    train_attack_pct = np.mean(y_train) * 100
    test_attack_pct  = np.mean(y_test)  * 100

    log.info("X_train shape     : %s", X_train.shape)
    log.info("X_test shape      : %s", X_test.shape)
    log.info("y_train shape     : %s", y_train.shape)
    log.info("y_test shape      : %s", y_test.shape)
    log.info("Train attack %%    : %.2f%%", train_attack_pct)
    log.info("Test attack %%     : %.2f%%", test_attack_pct)
    log.info("X_train mean      : %.6f (should be ~0.0)", X_train.mean())
    log.info("X_train std       : %.6f (should be ~1.0)", X_train.std())
    log.info("No NaN/Inf values : PASS")
    log.info("Binary labels     : PASS")
    log.info("=" * 50)
    log.info("Phase 1 complete. Ready for Phase 2 (model training).")


# ══════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════
def run_pipeline() -> None:
    log.info("Starting Phase 1 preprocessing pipeline")

    # 1. Load
    train_df, test_df = load_data(TRAIN_CSV, TEST_CSV)

    # 2. Drop unnecessary columns
    train_df = drop_columns(train_df, DROP_COLS)
    test_df  = drop_columns(test_df,  DROP_COLS)

    # 3. Clean (NaN / Inf)
    train_df = clean_data(train_df)
    test_df  = clean_data(test_df)

    # 4. Encode categorical features
    train_df, test_df, encoders = encode_categoricals(
        train_df, test_df, CATEGORICAL_COLS
    )

    # 5. Split features / labels
    X_train, X_test, y_train, y_test, feature_cols = split_features_labels(
        train_df, test_df, LABEL_COL
    )

    # 6. Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Convert labels to numpy
    y_train_np = y_train.to_numpy()
    y_test_np  = y_test.to_numpy()

    # 7. Save all artifacts
    save_artifacts(
        X_train_scaled, X_test_scaled,
        y_train_np, y_test_np,
        scaler, encoders, feature_cols
    )

    # 8. Validate
    validate_outputs(X_train_scaled, X_test_scaled, y_train_np, y_test_np)


if __name__ == "__main__":
    run_pipeline()
