# Student Performance Prediction System (SPPS)
### IS 108 – Intelligence System | Final Project SY 2025-2026

A Business Intelligence web application that predicts whether a student will **PASS** or **FAIL**  
using three machine learning algorithms: **KNN**, **SVM**, and **ANN**.

---

## 📁 Project Structure

```
student_prediction/
├── app.py                 # Flask routes & main app entry point
├── preprocessing.py       # Data loading, cleaning, encoding, scaling, splitting
├── model_training.py      # KNN, SVM, ANN training, evaluation, and prediction
├── student_data.csv       # Sample dataset (100 students)
├── requirements.txt       # Python dependencies
│
├── templates/             # Jinja2 HTML templates
│   ├── base.html          # Shared sidebar layout
│   ├── index.html         # Home page
│   ├── dataset.html       # Dataset management
│   ├── training.html      # Model training & hyperparameters
│   ├── prediction.html    # Live prediction form
│   └── results.html       # Comparison & evaluation
│
└── static/
    ├── css/
    │   └── style.css      # Full custom stylesheet
    └── js/
        └── main.js        # Sidebar toggle, drag-drop, flash auto-dismiss
```

---

## ⚙️ Installation

### 1. Prerequisites
- Python 3.10 or higher
- pip (Python package manager)

### 2. Create a virtual environment (recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> TensorFlow (~500 MB) will be downloaded on first install. This is normal.

---

## ▶️ Running the Application

```bash
python app.py
```

Then open your browser and go to:
```
http://127.0.0.1:5000
```

---

## 🔄 Usage Workflow

| Step | Page | Action |
|------|------|--------|
| 1 | **Dataset** | Load the sample dataset or upload your own CSV/Excel |
| 2 | **Training** | Configure hyperparameters, preprocess data, train models |
| 3 | **Prediction** | Enter a student profile and get predictions from all 3 models |
| 4 | **Results** | Compare accuracy, F1-score, confusion matrices side by side |

---

## 📊 Input Features

| Feature | Description | Range |
|---------|-------------|-------|
| `study_hours` | Daily study time (hours) | 0 – 12 |
| `attendance` | Class attendance rate (%) | 0 – 100 |
| `assignment_score` | Average assignment mark | 0 – 100 |
| `quiz_score` | Average quiz mark | 0 – 100 |
| `final_exam_score` | Final exam mark | 0 – 100 |

**Target:** `result` → `PASS` or `FAIL`

---

## 🤖 Algorithms

### K-Nearest Neighbor (KNN)
- Classifies by majority vote among the _k_ nearest training samples
- Metric: Euclidean distance
- Implemented with `sklearn.neighbors.KNeighborsClassifier`

### Support Vector Machine (SVM)
- Finds the maximum-margin hyperplane between PASS/FAIL
- Default kernel: RBF (Radial Basis Function)
- Implemented with `sklearn.svm.SVC`

### Artificial Neural Network (ANN)
- Feedforward network: Input → Dense(ReLU) → Dropout → Dense(ReLU) → Sigmoid
- Trained with Adam optimizer, binary cross-entropy loss
- Implemented with `tensorflow.keras`

---

## 📈 Evaluation Metrics
- **Accuracy** – Overall correct predictions
- **Precision** – Of predicted PASS, how many were actually PASS
- **Recall** – Of actual PASS, how many were predicted PASS
- **F1-Score** – Harmonic mean of precision and recall
- **Confusion Matrix** – TP, TN, FP, FN breakdown

---

## 🎓 Team Information
- **Course:** IS 108 – Intelligence System
- **Institution:** Caraga State University
- **School Year:** 2025 – 2026

---

## 📝 Notes
- The sample dataset (`student_data.csv`) contains 100 synthetic but realistic student records.
- You may replace it with any real dataset that contains the same columns.
- All preprocessing (missing-value imputation, label encoding, StandardScaler) is done automatically.
