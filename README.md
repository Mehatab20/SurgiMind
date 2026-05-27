# SurgiMind – AI Surgical Decision Support Assistant

A production-ready ML pipeline that predicts **surgical risk level** (HIGH / MEDIUM / LOW)
from clinical patient data using MIMIC-III style healthcare datasets.

---

## Project Structure

```
SurgiMind/
│
├── dataset/                        # Raw MIMIC-III CSV files (not committed to git)
│   ├── ADMISSIONS.csv
│   ├── PATIENTS.csv
│   ├── LABEVENTS.csv
│   ├── D_LABITEMS.csv
│   └── structured_medical_records.csv
│
├── models/                         # Saved model artefacts (auto-created after training)
│   ├── risk_model.pkl              # Trained RandomForestClassifier
│   ├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectoriser
│   └── confusion_matrix.png        # Evaluation confusion matrix
│
├── services/
│   ├── preprocessing.py            # Data loading, cleaning, merging
│   ├── feature_engineering.py      # Clinical text builder + risk label generator
│   └── prediction_service.py       # Reusable predict_risk() function
│
├── training/
│   └── train_model.py              # Full training pipeline (run this once)
│
├── utils/
│   └── helpers.py                  # Path resolution, logging, input validation
│
├── predict.py                      # Demo script – runs 5 sample predictions
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python training/train_model.py
```

This will:
- Load and merge all datasets from `dataset/`
- Generate synthetic surgical risk labels
- Train TF-IDF + RandomForest
- Print accuracy, classification report, and confusion matrix
- Save `models/risk_model.pkl` and `models/tfidf_vectorizer.pkl`

### 3. Run predictions

```bash
python predict.py
```

Runs 5 demo patient scenarios and prints structured prediction outputs.

---

## Training Flow

```
ADMISSIONS.csv ──┐
PATIENTS.csv     ├──▶ preprocessing.py ──▶ Merged DataFrame
LABEVENTS.csv    │
D_LABITEMS.csv ──┘
                              │
                              ▼
                   feature_engineering.py
                   • build_clinical_text()   → "sepsis emergency male elderly"
                   • assign_risk_label()     → HIGH / MEDIUM / LOW
                              │
                              ▼
                   TfidfVectorizer.fit_transform()
                              │
                              ▼
                   RandomForestClassifier.fit()
                              │
                              ▼
                   Evaluate → Save models/
```

---

## Prediction Flow

```
User Input (diagnosis, admission_type, gender, age)
                    │
                    ▼
        prediction_service.predict_risk()
                    │
            validate_inputs()
                    │
        build_single_clinical_text()
                    │
        tfidf_vectorizer.transform()
                    │
        random_forest.predict() + predict_proba()
                    │
                    ▼
        {
          "risk_level": "HIGH",
          "confidence": "92%",
          "possible_concerns": ["Sepsis", "Advanced Age (>70)"]
        }
```

---

## Flask API Integration

Your backend teammates can integrate the prediction service in a few lines:

```python
# app.py (Flask)
from flask import Flask, request, jsonify
from services.prediction_service import predict_risk

app = Flask(__name__)

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json()
    result = predict_risk(
        diagnosis     = data["diagnosis"],
        admission_type= data["admission_type"],
        gender        = data["gender"],
        age           = data["age"]
    )
    return jsonify(result)
```

Example request:
```json
POST /api/predict
{
  "diagnosis": "sepsis",
  "admission_type": "emergency",
  "gender": "male",
  "age": 74
}
```

Example response:
```json
{
  "risk_level": "HIGH",
  "confidence": "93.5%",
  "possible_concerns": ["Sepsis", "Advanced Age (>70)"],
  "clinical_text": "sepsis emergency male elderly advanced age"
}
```

---

## Streamlit Frontend Integration

```python
# streamlit_app.py
import streamlit as st
import sys, os
sys.path.insert(0, "/path/to/SurgiMind")
from services.prediction_service import predict_risk

diagnosis     = st.text_input("Diagnosis")
admission_type= st.selectbox("Admission Type", ["emergency", "elective", "urgent"])
gender        = st.selectbox("Gender", ["male", "female"])
age           = st.slider("Age", 0, 100, 50)

if st.button("Predict"):
    result = predict_risk(diagnosis, admission_type, gender, age)
    st.json(result)
```

---

## Risk Label Logic

| Risk Level | Conditions |
|------------|-----------|
| **HIGH**   | Sepsis, cardiac arrest, stroke, renal failure, cancer, shock, hepatic failure, haemorrhage, in-hospital death, age >70 + emergency |
| **MEDIUM** | Diabetes, hypertension, pneumonia, fracture, infection, COPD, DVT, GI bleed |
| **LOW**    | All other admissions |

---

## Model Details

| Component | Value |
|-----------|-------|
| Vectoriser | TF-IDF, max 5000 features, bigrams, English stop-words removed |
| Classifier | RandomForestClassifier, 100 trees, balanced class weight |
| Evaluation | Accuracy, Precision, Recall, F1 (weighted), Confusion Matrix |

---

## File Dependencies

- `predict.py` requires trained models in `models/`
- `train_model.py` requires CSV files in `dataset/`
- All paths resolve relative to the project root automatically

---

## Team Notes

| Role        | Entry Point |
|-------------|-------------|
| ML Engineer | `training/train_model.py`, `services/` |
| Backend     | `from services.prediction_service import predict_risk` |
| Frontend    | Call `/api/predict` POST endpoint |
| DB Admin    | Persist `result` dict to your predictions table |
