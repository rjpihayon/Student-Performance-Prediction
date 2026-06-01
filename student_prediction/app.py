"""
app.py
======
Main Flask application for the Student Performance Prediction System.
Provides routes for: Home, Dataset, Training, Prediction, and Results.
"""

import os
import json
import traceback

from flask import (
    Flask, render_template, request, jsonify,
    redirect, url_for, flash, session
)
import pandas as pd
import numpy as np

import preprocessing as prep
import model_training as mt

# ─── App setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "spps-secret-2025"   # needed for flash messages

# Load the default dataset at startup so the app works out-of-the-box
try:
    prep.load_default_dataset("student_data.csv")
except Exception:
    pass


# ─── Home ─────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    """Landing page with project overview."""
    return render_template("index.html")


# ─── Dataset ──────────────────────────────────────────────────────────────────

@app.route("/dataset", methods=["GET"])
def dataset():
    """Show the loaded dataset and its statistics."""
    df = prep.get_dataset()
    if df is None:
        flash("No dataset loaded. Please upload one.", "warning")
        return render_template("dataset.html", preview=None)

    preview = prep.build_preview(df)
    return render_template("dataset.html", preview=preview)


@app.route("/dataset/upload", methods=["POST"])
def upload_dataset():
    """Accept a CSV or Excel file upload."""
    if "file" not in request.files:
        flash("No file selected.", "danger")
        return redirect(url_for("dataset"))

    f = request.files["file"]
    if f.filename == "":
        flash("No file selected.", "danger")
        return redirect(url_for("dataset"))

    allowed = {".csv", ".xls", ".xlsx"}
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in allowed:
        flash("Only CSV and Excel files are supported.", "danger")
        return redirect(url_for("dataset"))

    try:
        prep.load_and_preview(f, f.filename)
        flash(f"Dataset '{f.filename}' loaded successfully!", "success")
    except Exception as e:
        flash(f"Error loading file: {e}", "danger")

    return redirect(url_for("dataset"))


@app.route("/dataset/load-default", methods=["POST"])
def load_default():
    """Reload the bundled sample dataset."""
    try:
        prep.load_default_dataset("student_data.csv")
        flash("Default sample dataset loaded!", "success")
    except Exception as e:
        flash(f"Could not load default dataset: {e}", "danger")
    return redirect(url_for("dataset"))


# ─── Training ─────────────────────────────────────────────────────────────────

@app.route("/training", methods=["GET"])
def training():
    """Model training configuration page."""
    df = prep.get_dataset()
    preprocessed = prep.get_splits()[0] is not None
    trained = bool(mt.get_results())
    return render_template(
        "training.html",
        has_data=df is not None,
        preprocessed=preprocessed,
        trained=trained,
        results=mt.get_results(),
    )


@app.route("/api/preprocess", methods=["POST"])
def api_preprocess():
    """AJAX: run the preprocessing pipeline."""
    try:
        data = request.get_json(silent=True) or {}
        test_size = float(data.get("test_size", 0.2))
        summary = prep.preprocess(test_size=test_size)
        return jsonify({"status": "ok", "summary": summary})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/train", methods=["POST"])
def api_train():
    """AJAX: train all three models with user-supplied hyperparameters."""
    try:
        if prep.get_splits()[0] is None:
            prep.preprocess()   # auto-preprocess with defaults

        data = request.get_json(silent=True) or {}
        results = mt.train_all(
            knn_k=int(data.get("knn_k", 5)),
            svm_kernel=data.get("svm_kernel", "rbf"),
            svm_c=float(data.get("svm_c", 1.0)),
            ann_epochs=int(data.get("ann_epochs", 50)),
            ann_units=int(data.get("ann_units", 32)),
        )
        # JSON-serialise numpy types
        results = json.loads(json.dumps(results, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else o))
        return jsonify({"status": "ok", "results": results})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


# ─── Prediction ───────────────────────────────────────────────────────────────

@app.route("/prediction", methods=["GET"])
def prediction():
    """Prediction input form."""
    trained = bool(mt.get_results())
    features = prep.get_feature_columns()
    return render_template("prediction.html", trained=trained, features=features)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """AJAX: predict outcome for one student."""
    try:
        if not mt.get_results():
            return jsonify({"status": "error", "message": "Models not trained yet."}), 400

        data = request.get_json(silent=True) or {}
        features = prep.get_feature_columns()

        # Collect values in the right order
        values = []
        for feat in features:
            val = data.get(feat)
            if val is None:
                return jsonify({"status": "error", "message": f"Missing feature: {feat}"}), 400
            values.append(float(val))

        scaled = prep.scale_single(values)
        output = mt.predict_single(scaled)

        # Serialise
        output = json.loads(json.dumps(output, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else o))
        return jsonify({"status": "ok", "prediction": output, "input": dict(zip(features, values))})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


# ─── Results comparison ───────────────────────────────────────────────────────

@app.route("/results", methods=["GET"])
def results():
    """Model comparison page."""
    trained = bool(mt.get_results())
    r = mt.get_results()
    return render_template("results.html", trained=trained, results=r)


# ─── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, port=5000)
