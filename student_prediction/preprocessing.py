"""
preprocessing.py
================
Handles all data loading, cleaning, and preparation steps
for the Student Performance Prediction System.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import io
import json


# ─── Global state (held in memory for the session) ────────────────────────────
_dataset: pd.DataFrame | None = None
_X_train = _X_test = _y_train = _y_test = None
_scaler: StandardScaler | None = None
_feature_columns: list[str] = []
_target_column: str = "result"


# ─── Helpers ──────────────────────────────────────────────────────────────────

def set_dataset(df: pd.DataFrame) -> None:
    """Store the loaded dataframe globally."""
    global _dataset
    _dataset = df


def get_dataset() -> pd.DataFrame | None:
    return _dataset


def get_splits():
    return _X_train, _X_test, _y_train, _y_test


def get_scaler() -> StandardScaler | None:
    return _scaler


def get_feature_columns() -> list[str]:
    return _feature_columns


# ─── Core preprocessing pipeline ──────────────────────────────────────────────

def load_and_preview(file_obj, filename: str) -> dict:
    """
    Read a CSV/Excel upload and return a preview dict.
    Sets the global _dataset.
    """
    if filename.endswith(".csv"):
        df = pd.read_csv(file_obj)
    else:
        df = pd.read_excel(file_obj)

    set_dataset(df)
    return build_preview(df)


def load_default_dataset(path: str = "student_data.csv") -> dict:
    """Load the bundled sample dataset."""
    df = pd.read_csv(path)
    set_dataset(df)
    return build_preview(df)


def build_preview(df: pd.DataFrame) -> dict:
    """
    Return a JSON-serialisable summary for the Dataset page.
    """
    info = {
        "shape": list(df.shape),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": df.isnull().sum().to_dict(),
        "head": df.head(10).to_dict(orient="records"),
        "stats": df.describe(include="all").fillna("").to_dict(),
        "class_distribution": (
            df[_target_column].value_counts().to_dict()
            if _target_column in df.columns
            else {}
        ),
    }
    return info


def preprocess(test_size: float = 0.2, random_state: int = 42) -> dict:
    """
    Full preprocessing pipeline:
      1. Drop non-feature columns (student_id, etc.)
      2. Handle missing values
      3. Encode the target label
      4. Scale numeric features
      5. Train/test split
    Returns a summary dict.
    """
    global _X_train, _X_test, _y_train, _y_test, _scaler, _feature_columns

    df = _dataset.copy()

    # ── 1. Drop identifier columns ──────────────────────────────────────────
    drop_cols = [c for c in df.columns if c.lower() in ("student_id", "id")]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    # ── 2. Handle missing values ─────────────────────────────────────────────
    missing_before = int(df.isnull().sum().sum())
    for col in df.select_dtypes(include="number").columns:
        df[col].fillna(df[col].median(), inplace=True)
    for col in df.select_dtypes(include="object").columns:
        df[col].fillna(df[col].mode()[0], inplace=True)
    missing_after = int(df.isnull().sum().sum())

    # ── 3. Encode target ─────────────────────────────────────────────────────
    le = LabelEncoder()
    df[_target_column] = le.fit_transform(df[_target_column])   # FAIL→0, PASS→1

    # ── 4. Separate features / target ────────────────────────────────────────
    X = df.drop(columns=[_target_column])
    y = df[_target_column]
    _feature_columns = list(X.columns)

    # ── 5. Feature scaling ───────────────────────────────────────────────────
    _scaler = StandardScaler()
    X_scaled = _scaler.fit_transform(X)

    # ── 6. Train/test split ──────────────────────────────────────────────────
    _X_train, _X_test, _y_train, _y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )

    summary = {
        "total_samples": len(df),
        "train_samples": len(_X_train),
        "test_samples": len(_X_test),
        "features": _feature_columns,
        "target": _target_column,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "class_distribution": y.value_counts().to_dict(),
        "test_size": test_size,
    }
    return summary


def scale_single(values: list) -> np.ndarray:
    """
    Scale a single input row for live prediction.
    Requires preprocess() to have been called first.
    """
    if _scaler is None:
        raise RuntimeError("Call preprocess() before predicting.")
    arr = np.array(values, dtype=float).reshape(1, -1)
    return _scaler.transform(arr)
