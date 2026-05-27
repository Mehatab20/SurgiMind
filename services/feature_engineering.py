# =============================================================================
# services/feature_engineering.py
# SurgiMind – AI Surgical Decision Support Assistant
#
# PURPOSE:
#   Transforms the cleaned DataFrame into ML-ready features using a
#   SCORE-BASED risk labelling system that produces balanced
#   HIGH / MEDIUM / LOW classes.
#
# KEY DESIGN:
#   Instead of simple keyword matching (which caused ALL-HIGH labels),
#   every patient receives a numeric risk score (0–100) built from
#   independent, weighted signals:
#
#       1. Diagnosis severity      (0–50 pts)
#       2. Age                     (0–20 pts)
#       3. Admission type          (0–15 pts)
#       4. Abnormal lab count      (0–15 pts)
#
#   Score thresholds:
#       >= 55  →  HIGH
#       >= 25  →  MEDIUM
#        < 25  →  LOW
#
#   This guarantees class diversity even when most admissions are
#   EMERGENCY, because emergency alone only contributes 15 pts.
#
# FUNCTIONS (public API — do NOT rename, other modules depend on these):
#   build_clinical_text()         row  → str
#   assign_risk_label()           row  → "HIGH" | "MEDIUM" | "LOW"
#   prepare_features()            df   → (X: Series, y: Series)
#   build_single_clinical_text()  args → str   [used by prediction_service]
# =============================================================================

import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.helpers import log


# =============================================================================
# SCORING TABLES
# Each entry: (substring_to_match, score)
# Strings are matched against the FULL diagnosis text (lowercased).
# Entries are evaluated top-to-bottom; ALL matching entries are summed.
# Score is capped at 50 before being combined with other signals.
# =============================================================================

DIAGNOSIS_SCORE_TABLE = [
    # ── Tier 5 – Immediately life-threatening (40–50 pts) ────────────────────
    ("vf arrest",               50),
    ("cardiac arrest",          50),
    ("ventricular fibrillation",50),
    ("stemi",                   48),
    ("aortic stenosis",         46),
    ("status epilepticus",      45),
    ("intracranial hemorrhage", 45),
    ("subdural hematoma",       44),
    ("basal ganglin bleed",     44),
    ("acute subdural",          44),
    ("urosepsis",               43),
    ("sepsis",                  43),   # covers sepsis, sepsis;uti, sepsis;pneumonia
    ("liver failure",           42),
    ("hepatic encep",           42),
    ("renal failiure",          42),   # note: MIMIC typo "failiure"
    ("renal failure",           42),
    ("respiratory failure",     42),
    ("acute respiratory distress",42),
    ("hypotension;unresponsive",41),
    ("critical aortic",         41),
    ("pulmonary edema, mi",     40),
    ("mi chf",                  40),
    ("inferior myocardial",     40),
    ("stroke",                  40),
    ("cerebrovascular accident",40),

    # ── Tier 4 – Severe / high acuity (28–38 pts) ────────────────────────────
    ("variceal bleed",          38),
    ("lung cancer",             37),
    ("non small cell cancer",   37),
    ("metastatic melanoma",     37),
    ("metastic melanoma",       37),
    ("brain metastases",        37),
    ("esophageal ca",           37),
    ("esophageal cancer",       37),
    ("renal cancer",            36),
    ("aromegley;burkitts",      36),
    ("chronic myelogenous leuk",36),
    ("volvulus",                35),
    ("tracheal esophageal",     35),
    ("tracheal stenosis",       35),
    ("pericardial effusion",    33),
    ("acute pulmonary embolism",33),
    ("overdose",                33),
    ("hypotension",             32),    # covers hypotension;telemetry etc.
    ("gastrointestinal bleed",  31),
    ("upper gi bleed",          31),
    ("lower gi bleed",          31),
    ("acute cholangitis",       30),
    ("cholangitis",             29),
    ("congestive heart failure",29),
    ("unstable angina",         29),
    ("motor vehicle accident",  28),
    ("motorcycle accident",     28),
    ("s/p fall",                26),

    # ── Tier 3 – Moderate acuity (15–25 pts) ─────────────────────────────────
    ("pneumonia",               24),
    ("respiratory distress",    23),
    ("shortness of breath",     20),
    ("tachypnea",               20),
    ("seizure",                 20),
    ("acute cholecystitis",     20),
    ("cholecystitis",           19),
    ("alcoholic hepatitis",     19),
    ("hepatitis",               18),
    ("abscess",                 18),
    ("cellulitis",              17),
    ("urinary tract infection", 17),
    ("pyelonephritis",          17),
    ("hyponatremia",            16),
    ("hypoglycemia",            16),
    ("bradycardia",             16),
    ("syncope",                 16),
    ("altered mental status",   16),
    ("failure to thrive",       15),
    ("fever",                   15),
    ("pleural effusion",        15),
    ("mediastinal adenopathy",  15),
    ("chest pain",              15),
    ("abdominal pain",          15),
    ("asthma",                  15),
    ("elevated liver functions",15),

    # ── Tier 2 – Mild / elective (5–14 pts) ──────────────────────────────────
    ("fracture",                14),
    ("humeral fracture",        14),
    ("hip fracture",            14),
    ("facial numbness",         10),
    ("headache",                 8),
    ("recurrent left carotid",   8),
    ("pre hydration",            5),

    # ── Tier 1 – Planned/elective procedures (0–4 pts) ───────────────────────
    ("/sda",                     2),    # "same day admission" suffix in MIMIC
    ("bypass graft",             4),
    ("valve replacement",        4),
    ("cath",                     3),    # cardiac catheterisation
    ("telemetry",                2),
]


# =============================================================================
# HELPER: DIAGNOSIS SCORE
# =============================================================================

def _diagnosis_score(diagnosis: str) -> int:
    """
    Returns a score 0–50 for the diagnosis string by summing all matching
    entries from DIAGNOSIS_SCORE_TABLE, then capping at 50.
    Using summation (not first-match) captures compound diagnoses like
    "sepsis;pneumonia;telemetry" correctly.
    """
    diag = str(diagnosis).lower().strip()
    total = 0
    for keyword, pts in DIAGNOSIS_SCORE_TABLE:
        if keyword in diag:
            total += pts
    return min(total, 50)


# =============================================================================
# HELPER: AGE SCORE
# =============================================================================

def _age_score(age) -> int:
    """
    Returns 0–20 pts based on patient age.
    Older patients carry more surgical risk.
    """
    try:
        age = float(age)
    except (TypeError, ValueError):
        return 5   # default for unknown age

    if age > 85:   return 20
    if age > 75:   return 17
    if age > 65:   return 13
    if age > 55:   return 9
    if age > 40:   return 5
    if age > 18:   return 2
    return 3       # paediatric — small bump for complexity


# =============================================================================
# HELPER: ADMISSION TYPE SCORE
# =============================================================================

def _admission_type_score(admission_type: str) -> int:
    """
    Returns 0–15 pts based on admission type.
    Emergency ≠ automatically HIGH when combined with a mild diagnosis.
    """
    adm = str(admission_type).lower().strip()
    if adm == "emergency": return 15
    if adm == "urgent":    return 10
    if adm == "elective":  return  0
    return 5   # unknown / newborn


# =============================================================================
# HELPER: LAB SCORE
# =============================================================================

def _lab_score(abnormal_lab_count) -> int:
    """
    Returns 0–15 pts based on number of abnormal lab results.
    """
    try:
        count = int(abnormal_lab_count)
    except (TypeError, ValueError):
        return 0

    if count >= 15: return 15
    if count >= 10: return 12
    if count >= 6:  return  8
    if count >= 3:  return  4
    if count >= 1:  return  2
    return 0


# =============================================================================
# SCORE → LABEL THRESHOLDS
# =============================================================================
# Total possible score: 50 + 20 + 15 + 15 = 100
#
# Calibrated against this MIMIC-III sample where ~92% admissions are EMERGENCY
# and many diagnoses are severe. Thresholds are set so that:
#   • purely severe diagnoses (sepsis, cardiac arrest) → HIGH
#   • moderate diagnoses (pneumonia, UTI, fracture)    → MEDIUM
#   • mild/elective with young/middle-aged patient     → LOW

HIGH_THRESHOLD   = 55   # score >= 55 → HIGH
MEDIUM_THRESHOLD = 25   # score >= 25 → MEDIUM
                        # score <  25 → LOW


# =============================================================================
# STEP 1 – ASSIGN RISK LABEL  (primary public API)
# =============================================================================

def assign_risk_label(row: pd.Series) -> str:
    """
    Assigns a surgical risk category using a weighted scoring system.

    Scoring components:
        diagnosis score   0–50 pts  (severity of diagnosis)
        age score         0–20 pts  (older = higher risk)
        admission score   0–15 pts  (emergency > urgent > elective)
        lab score         0–15 pts  (more abnormal labs = higher risk)
        ─────────────────────────
        TOTAL             0–100 pts

    Thresholds:
        >= 55  →  HIGH
        >= 25  →  MEDIUM
         < 25  →  LOW

    Special override:
        hospital_expire_flag == 1  →  always HIGH (patient died in hospital)

    Args:
        row (pd.Series): One row from the preprocessed DataFrame

    Returns:
        str: "HIGH", "MEDIUM", or "LOW"
    """
    # ── Hard override: in-hospital death ─────────────────────────────────────
    if int(row.get("hospital_expire_flag", 0) or 0) == 1:
        return "HIGH"

    # ── Component scores ──────────────────────────────────────────────────────
    d_score   = _diagnosis_score(row.get("diagnosis", ""))
    a_score   = _age_score(row.get("age", 50))
    adm_score = _admission_type_score(row.get("admission_type", ""))
    l_score   = _lab_score(row.get("abnormal_lab_count", 0))

    total = d_score + a_score + adm_score + l_score

    # ── Threshold decision ────────────────────────────────────────────────────
    if total >= HIGH_THRESHOLD:
        return "HIGH"
    elif total >= MEDIUM_THRESHOLD:
        return "MEDIUM"
    else:
        return "LOW"


# =============================================================================
# STEP 2 – BUILD CLINICAL TEXT  (primary public API)
# =============================================================================

def build_clinical_text(row: pd.Series) -> str:
    """
    Combines clinical fields into a single text string for TF-IDF.

    The string encodes:
        - diagnosis verbatim
        - admission type
        - gender
        - descriptive age bucket (e.g. "elderly", "young adult")
        - abnormal lab tokens prefixed with "abnormal_"
        - severity signal tokens ("critical_labs", "multiple_abnormal_labs")

    Underscores join multi-word concepts so TF-IDF treats them as single tokens.

    Args:
        row (pd.Series): One row from the preprocessed DataFrame

    Returns:
        str: Space-separated clinical text string (all lowercase)
    """
    parts = []

    # ── Diagnosis ─────────────────────────────────────────────────────────────
    diagnosis = str(row.get("diagnosis", "")).strip().lower()
    if diagnosis and diagnosis != "nan":
        # Replace semicolons/slashes with spaces so compound diagnoses tokenise well
        diagnosis_clean = diagnosis.replace(";", " ").replace("/", " ").replace("\\", " ")
        parts.append(diagnosis_clean)

    # ── Admission type ────────────────────────────────────────────────────────
    adm_type = str(row.get("admission_type", "")).strip().lower()
    if adm_type and adm_type not in ("nan", "unknown"):
        parts.append(adm_type)

    # ── Gender ────────────────────────────────────────────────────────────────
    gender = str(row.get("gender", "")).strip().lower()
    if gender and gender not in ("nan", "unknown"):
        parts.append(gender)

    # ── Age tokens ────────────────────────────────────────────────────────────
    age = row.get("age", np.nan)
    if pd.notna(age):
        age = float(age)
        if age < 18:
            parts.append("pediatric_patient")
        elif age < 40:
            parts.append("young_adult_patient")
        elif age < 55:
            parts.append("middle_aged_patient")
        elif age < 65:
            parts.append("senior_patient")
        elif age < 75:
            parts.append("elderly_patient")
        else:
            parts.append("very_elderly_patient")
            parts.append("advanced_age")          # double token → more TF-IDF weight

    # ── Abnormal lab summary ──────────────────────────────────────────────────
    lab_summary = str(row.get("abnormal_lab_summary", "")).strip().lower()
    if lab_summary and lab_summary != "nan":
        # Prefix each lab name to distinguish from diagnosis tokens
        lab_tokens = [t for t in lab_summary.split() if t][:12]  # cap at 12
        parts.extend([f"abnormal_{t}" for t in lab_tokens])

    # ── Lab count signal tokens ───────────────────────────────────────────────
    lab_count = int(row.get("abnormal_lab_count", 0) or 0)
    if lab_count >= 15:
        parts.append("critical_lab_count")
        parts.append("multiple_abnormal_labs")
    elif lab_count >= 6:
        parts.append("multiple_abnormal_labs")
    elif lab_count >= 1:
        parts.append("some_abnormal_labs")

    # ── Risk score signal (adds interpretable numeric signal to text) ─────────
    d_score   = _diagnosis_score(row.get("diagnosis", ""))
    if d_score >= 40:
        parts.append("high_severity_diagnosis")
    elif d_score >= 20:
        parts.append("moderate_severity_diagnosis")
    else:
        parts.append("low_severity_diagnosis")

    return " ".join(parts)


# =============================================================================
# STEP 3 – ORCHESTRATION  (primary public API)
# =============================================================================

def prepare_features(df: pd.DataFrame):
    """
    Applies clinical text building and risk label generation to the full dataset.

    Steps:
        1. Build clinical_text column
        2. Remove rows where clinical_text is empty
        3. Assign risk_label using score-based system
        4. Log class distribution with counts

    Args:
        df (pd.DataFrame): Preprocessed DataFrame from preprocessing.py

    Returns:
        Tuple[pd.Series, pd.Series]:
            X  – Series of combined clinical text strings
            y  – Series of risk labels ("HIGH", "MEDIUM", "LOW")
    """
    log("Building clinical text features...")
    df = df.copy()

    # ── Build combined text per admission ─────────────────────────────────────
    df["clinical_text"] = df.apply(build_clinical_text, axis=1)

    # ── Drop rows where clinical text is empty ────────────────────────────────
    before = len(df)
    df = df[df["clinical_text"].str.strip() != ""].copy()
    if before - len(df) > 0:
        log(f"Dropped {before - len(df)} rows with empty clinical text.")

    # ── Assign risk labels ────────────────────────────────────────────────────
    log("Generating surgical risk labels using score-based system...")
    df["risk_label"] = df.apply(assign_risk_label, axis=1)

    # ── Detailed distribution log ─────────────────────────────────────────────
    dist   = df["risk_label"].value_counts().to_dict()
    total  = len(df)
    high   = dist.get("HIGH",   0)
    medium = dist.get("MEDIUM", 0)
    low    = dist.get("LOW",    0)

    log("─" * 50)
    log(f"Risk label distribution:")
    log(f"  HIGH   : {high:>4}  ({high/total*100:.1f}%)")
    log(f"  MEDIUM : {medium:>4}  ({medium/total*100:.1f}%)")
    log(f"  LOW    : {low:>4}  ({low/total*100:.1f}%)")
    log(f"  TOTAL  : {total:>4}")
    log("─" * 50)

    # ── Warn if any class is still missing ───────────────────────────────────
    for label in ("HIGH", "MEDIUM", "LOW"):
        if dist.get(label, 0) == 0:
            log(f"WARNING: Class '{label}' has 0 samples. "
                f"Consider adjusting score thresholds.", level="WARNING")

    X = df["clinical_text"]
    y = df["risk_label"]

    log(f"Feature preparation complete. Total samples: {len(X)}")
    return X, y


# =============================================================================
# SINGLE-RECORD UTILITY  (used by prediction_service.py – do NOT rename)
# =============================================================================

def build_single_clinical_text(
    diagnosis: str,
    admission_type: str,
    gender: str,
    age: float,
    abnormal_lab_summary: str = ""
) -> str:
    """
    Builds a clinical text string for a single patient at inference time.
    Called by prediction_service.predict_risk().

    Args:
        diagnosis            (str)   : Patient diagnosis
        admission_type       (str)   : e.g. "emergency", "elective"
        gender               (str)   : "male" / "female"
        age                  (float) : Age in years
        abnormal_lab_summary (str)   : Space-separated abnormal lab labels

    Returns:
        str: Clinical text ready for TF-IDF transform
    """
    lab_count = len([t for t in abnormal_lab_summary.split() if t]) \
                if abnormal_lab_summary else 0

    mock_row = pd.Series({
        "diagnosis"            : diagnosis,
        "admission_type"       : admission_type,
        "gender"               : gender,
        "age"                  : age,
        "abnormal_lab_summary" : abnormal_lab_summary,
        "abnormal_lab_count"   : lab_count,
        "hospital_expire_flag" : 0,
    })
    return build_clinical_text(mock_row)