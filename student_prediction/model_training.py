"""
model_training.py
=================
Trains, evaluates, and stores KNN, SVM, and ANN models
for the Student Performance Prediction System.
"""

import numpy as np
import json
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# TensorFlow / Keras (ANN)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from preprocessing import get_splits

# ─── In-memory model store ─────────────────────────────────────────────────────
_models: dict = {}          # name → fitted sklearn model or keras model
_results: dict = {}         # name → metrics dict


def get_results() -> dict:
    return _results


def get_model(name: str):
    return _models.get(name)


# ─── Evaluation helper ─────────────────────────────────────────────────────────

def _evaluate(name: str, y_true, y_pred) -> dict:
    """Compute and store all evaluation metrics for a model."""
    cm = confusion_matrix(y_true, y_pred).tolist()
    metrics = {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm,
        # Raw counts for the confusion matrix visual
        "tn": cm[0][0], "fp": cm[0][1],
        "fn": cm[1][0], "tp": cm[1][1],
        "report": classification_report(
            y_true, y_pred,
            target_names=["FAIL", "PASS"],
            output_dict=True
        ),
    }
    _results[name] = metrics
    return metrics


# ─── KNN ───────────────────────────────────────────────────────────────────────

def train_knn(n_neighbors: int = 5) -> dict:
    """Train K-Nearest Neighbor classifier."""
    X_train, X_test, y_train, y_test = get_splits()

    model = KNeighborsClassifier(n_neighbors=n_neighbors, metric="euclidean")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    _models["knn"] = model
    metrics = _evaluate("knn", y_test, y_pred)
    metrics["params"] = {"n_neighbors": n_neighbors}
    return metrics


# ─── SVM ───────────────────────────────────────────────────────────────────────

def train_svm(kernel: str = "rbf", C: float = 1.0) -> dict:
    """Train Support Vector Machine classifier."""
    X_train, X_test, y_train, y_test = get_splits()

    model = SVC(kernel=kernel, C=C, probability=True, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    _models["svm"] = model
    metrics = _evaluate("svm", y_test, y_pred)
    metrics["params"] = {"kernel": kernel, "C": C}
    return metrics


# ─── ANN ───────────────────────────────────────────────────────────────────────

def train_ann(epochs: int = 50, hidden_units: int = 32) -> dict:
    """
    Train a simple feedforward Artificial Neural Network.
    Architecture: Input → Dense(hidden_units, relu) → Dense(16, relu) → Dense(1, sigmoid)
    """
    X_train, X_test, y_train, y_test = get_splits()
    n_features = X_train.shape[1]

    # Build model
    model = keras.Sequential([
        layers.Input(shape=(n_features,)),
        layers.Dense(hidden_units, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ], name="ANN_StudentPredictor")

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # Train (capture history for optional plotting)
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=16,
        verbose=0
    )

    # Predict
    y_prob = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    _models["ann"] = model
    metrics = _evaluate("ann", y_test, y_pred)
    metrics["params"] = {"epochs": epochs, "hidden_units": hidden_units}

    # Store loss/accuracy curves (last 10 epochs for display)
    metrics["history"] = {
        "loss":     [round(v, 4) for v in history.history["loss"][-10:]],
        "val_loss": [round(v, 4) for v in history.history["val_loss"][-10:]],
        "acc":      [round(v, 4) for v in history.history["accuracy"][-10:]],
        "val_acc":  [round(v, 4) for v in history.history["val_accuracy"][-10:]],
    }
    return metrics


# ─── Train all at once ─────────────────────────────────────────────────────────

def train_all(
    knn_k: int = 5,
    svm_kernel: str = "rbf",
    svm_c: float = 1.0,
    ann_epochs: int = 50,
    ann_units: int = 32,
) -> dict:
    """Convenience wrapper – trains KNN, SVM, and ANN sequentially."""
    results = {}
    results["knn"] = train_knn(n_neighbors=knn_k)
    results["svm"] = train_svm(kernel=svm_kernel, C=svm_c)
    results["ann"] = train_ann(epochs=ann_epochs, hidden_units=ann_units)
    return results


# ─── Live prediction ───────────────────────────────────────────────────────────

def predict_single(scaled_input: np.ndarray) -> dict:
    """
    Run a single (already-scaled) input through all trained models.
    Returns per-model prediction + probability.
    """
    if not _models:
        raise RuntimeError("No models trained yet. Call train_all() first.")

    label_map = {0: "FAIL", 1: "PASS"}
    output = {}

    # KNN
    if "knn" in _models:
        knn_pred = int(_models["knn"].predict(scaled_input)[0])
        knn_prob = _models["knn"].predict_proba(scaled_input)[0]
        output["knn"] = {
            "label": label_map[knn_pred],
            "confidence": round(float(max(knn_prob)) * 100, 1),
            "prob_fail":  round(float(knn_prob[0]) * 100, 1),
            "prob_pass":  round(float(knn_prob[1]) * 100, 1),
        }

    # SVM
    if "svm" in _models:
        svm_pred = int(_models["svm"].predict(scaled_input)[0])
        svm_prob = _models["svm"].predict_proba(scaled_input)[0]
        output["svm"] = {
            "label": label_map[svm_pred],
            "confidence": round(float(max(svm_prob)) * 100, 1),
            "prob_fail":  round(float(svm_prob[0]) * 100, 1),
            "prob_pass":  round(float(svm_prob[1]) * 100, 1),
        }

    # ANN
    if "ann" in _models:
        ann_prob_pass = float(_models["ann"].predict(scaled_input, verbose=0).flatten()[0])
        ann_pred = int(ann_prob_pass >= 0.5)
        output["ann"] = {
            "label": label_map[ann_pred],
            "confidence": round(max(ann_prob_pass, 1 - ann_prob_pass) * 100, 1),
            "prob_fail":  round((1 - ann_prob_pass) * 100, 1),
            "prob_pass":  round(ann_prob_pass * 100, 1),
        }

    # Majority vote
    labels = [v["label"] for v in output.values()]
    majority = max(set(labels), key=labels.count)
    output["majority_vote"] = majority

    return output
