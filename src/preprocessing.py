"""
AXEE Module 1 (Part A): Data Ingestion, Hygiene, Sanitization, and Stratified Partitioning.
Implements FR-1.1 and FR-1.2.
"""
from typing import Tuple, Dict
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


SENSITIVE_IDENTIFIERS = [
    "Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP",
    "Timestamp", "MAC Address", "srcip", "dstip", "stime", "ltime"
]


def sanitize_and_preprocess(
    df: pd.DataFrame,
    target_col: str,
    sample_size: int = 500,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Executes deterministic 4-stage preprocessing:
    1. Security identifier sanitization (IP/MAC/Timestamp removal)
    2. Duplicate & corrupted packet pruning + median imputation
    3. Categorical one-hot encoding
    4. Stratified 70/15/15 splitting + Z-score standardization fit strictly on training split.
    """
    df = df.copy()
    # Stage 1: Sanitize network identifiers
    drop_cols = [c for c in SENSITIVE_IDENTIFIERS if c in df.columns]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    # Stage 2: Hygiene scrubbing
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.drop_duplicates(inplace=True)

    y_raw = df[target_col].astype(int).values
    X_df = df.drop(columns=[target_col])

    # Impute missing numeric values with column median
    num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_df.select_dtypes(exclude=[np.number]).columns.tolist()
    for col in num_cols:
        X_df[col] = X_df[col].fillna(X_df[col].median())

    # Stage 3: One-hot encode categorical attributes
    if cat_cols:
        X_df = pd.get_dummies(X_df, columns=cat_cols, drop_first=False, dtype=float)

    # Stratified subsample to exact n = 500
    if len(X_df) > sample_size:
        X_df, _, y_raw, _ = train_test_split(
            X_df, y_raw, train_size=sample_size, stratify=y_raw, random_state=seed
        )

    # Stage 4: Stratified 70/15/15 split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_df.values, y_raw, test_size=0.30, stratify=y_raw, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    # Fit Z-score standardization strictly on training partition (prevents leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train_scaled,
        "y_train": y_train,
        "X_val": X_val_scaled,
        "y_val": y_val,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "feature_names": list(X_df.columns),
    }


def generate_demo_telemetry(n_samples: int = 500, n_features: int = 80, seed: int = 42) -> pd.DataFrame:
    """Generates balanced benchmark-schema telemetry for offline verification runs."""
    rng = np.random.default_rng(seed)
    n_pos = n_samples // 2
    n_neg = n_samples - n_pos

    X_neg = rng.normal(0.0, 1.0, size=(n_neg, n_features))
    X_pos = rng.normal(0.0, 1.0, size=(n_pos, n_features))
    # Inject discriminative signal into top salient features
    X_pos[:, :8] += rng.normal(1.25, 0.35, size=(n_pos, 8))

    X = np.vstack([X_neg, X_pos])
    y = np.concatenate([np.zeros(n_neg, dtype=int), np.ones(n_pos, dtype=int)])

    cols = [f"F_{i:03d}" for i in range(1, n_features + 1)]
    df = pd.DataFrame(X, columns=cols)
    df["label"] = y
    return df
