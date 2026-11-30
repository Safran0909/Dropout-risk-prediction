"""
Project 13: Dropout Risk Prediction - model training
Trains Logistic Regression and Random Forest on the UCI
"Predict Students' Dropout and Academic Success" dataset (data.csv)
and saves the models plus evaluation results into ./models/.

Run:  python train_model.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = "data.csv"
MODEL_DIR = "models"
MEDIUM_CUTOFF, HIGH_CUTOFF = 0.30, 0.60   # risk bands: Low < 30%, Medium 30-60%, High > 60%

# ------------------------------------------------------------------ features
# Grouped by the four themes of the project. The UCI data has no attendance %
# or hostel column, so the closest available proxies are used (see README).
MARKS = [
    "Admission grade",
    "Previous qualification (grade)",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (approved)",
]
ATTENDANCE_PROXY = [  # exams sat, and units never assessed
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (without evaluations)",
]
FINANCIAL = ["Scholarship holder", "Debtor", "Tuition fees up to date"]
HOSTEL_PROXY = ["Displaced"]  # lives away from home
PROFILE = ["Age at enrollment", "Gender"]
CATEGORICAL = ["Course"]

NUMERIC = MARKS + ATTENDANCE_PROXY + ["Age at enrollment"]
BINARY = FINANCIAL + HOSTEL_PROXY + ["Gender"]
FEATURES = NUMERIC + BINARY + CATEGORICAL

THEME_OF = {}
for f in MARKS:
    THEME_OF[f] = "Marks"
for f in ATTENDANCE_PROXY:
    THEME_OF[f] = "Attendance"
for f in FINANCIAL:
    THEME_OF[f] = "Financial aid"
for f in HOSTEL_PROXY:
    THEME_OF[f] = "Hostel / away from home"
for f in PROFILE + CATEGORICAL:
    THEME_OF[f] = "Student profile"

LABELS = {
    "Admission grade": "Admission grade",
    "Previous qualification (grade)": "Previous qualification grade",
    "Curricular units 1st sem (grade)": "Semester 1 grade",
    "Curricular units 2nd sem (grade)": "Semester 2 grade",
    "Curricular units 1st sem (enrolled)": "Semester 1 units enrolled",
    "Curricular units 1st sem (approved)": "Semester 1 units approved",
    "Curricular units 2nd sem (enrolled)": "Semester 2 units enrolled",
    "Curricular units 2nd sem (approved)": "Semester 2 units approved",
    "Curricular units 1st sem (evaluations)": "Semester 1 evaluations taken",
    "Curricular units 1st sem (without evaluations)": "Semester 1 units with no evaluation",
    "Curricular units 2nd sem (evaluations)": "Semester 2 evaluations taken",
    "Curricular units 2nd sem (without evaluations)": "Semester 2 units with no evaluation",
    "Scholarship holder": "Scholarship", "Debtor": "Unpaid dues (debtor)",
    "Tuition fees up to date": "Tuition fees up to date", "Displaced": "Lives away from home",
    "Age at enrollment": "Age at enrollment", "Gender": "Gender", "Course": "Course",
}

COURSES = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}


def load_data(path=DATA_PATH):
    """Read the UCI csv (semicolon separated) or any comma separated version."""
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=",", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    return df


def to_binary(df):
    """Dropout = 1, Graduate = 0. 'Enrolled' students have no final outcome yet."""
    df = df[df["Target"].isin(["Dropout", "Graduate"])].copy()
    df["dropout"] = (df["Target"] == "Dropout").astype(int)
    return df


def clean(df):
    """Used for uploaded CSVs: strip column names."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    return df


def group_name(feature_name):
    """'cat__Course_9500' -> 'Course', 'num__Age at enrollment' -> 'Age at enrollment'."""
    n = feature_name.split("__", 1)[1]
    for c in CATEGORICAL:
        if n.startswith(c + "_"):
            return c
    return n


def build_models():
    def prep(scale):
        return ColumnTransformer([
            ("num", StandardScaler() if scale else "passthrough", NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])

    lr = Pipeline([
        ("prep", prep(True)),
        ("clf", LogisticRegression(max_iter=3000, random_state=SEED)),
    ])
    rf = Pipeline([
        ("prep", prep(False)),
        ("clf", RandomForestClassifier(
            n_estimators=400, max_depth=10, min_samples_leaf=4,
            random_state=SEED, n_jobs=-1)),
    ])
    return {"Logistic Regression": lr, "Random Forest": rf}


def feature_names(pipe):
    return list(pipe.named_steps["prep"].get_feature_names_out())


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    raw = load_data()
    df = to_binary(raw)
    X, y = df[FEATURES], df["dropout"]
    print(f"Students used: {len(df)}  (dropout rate {y.mean():.1%}, "
          f"{len(raw) - len(df)} 'Enrolled' rows excluded)")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    out = {"n_students": int(len(df)), "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
           "dropout_rate": float(y.mean()), "models": {}}
    test_probs = []

    for name, model in build_models().items():
        cv_auc = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        prob = model.predict_proba(X_te)[:, 1]
        test_probs.append(prob)
        fpr, tpr, _ = roc_curve(y_te, prob)
        idx = np.linspace(0, len(fpr) - 1, min(150, len(fpr))).astype(int)
        flag = prob >= MEDIUM_CUTOFF

        info = {
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, prob),
            "cv_roc_auc": float(cv_auc),
            "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
            "roc": {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist()},
            "flag_medium_plus": {
                "precision": float(precision_score(y_te, flag)),
                "recall": float(recall_score(y_te, flag)),
                "f1": float(f1_score(y_te, flag)),
                "flagged_share": float(flag.mean()),
            },
        }
        clf = model.named_steps["clf"]
        names = feature_names(model)
        raw_imp = clf.feature_importances_ if name == "Random Forest" else np.abs(clf.coef_[0])
        grouped = {}
        for n, v in zip(names, raw_imp):
            g = group_name(n)
            grouped[g] = grouped.get(g, 0) + float(v)
        total = sum(grouped.values())
        info["importance"] = {k: v / total for k, v in sorted(grouped.items(), key=lambda kv: -kv[1])}
        out["models"][name] = info

        joblib.dump(model, f"{MODEL_DIR}/{name.lower().replace(' ', '_')}.joblib")
        print(f"{name}: acc={info['accuracy']:.3f} precision={info['precision']:.3f} "
              f"recall={info['recall']:.3f} f1={info['f1']:.3f} auc={info['roc_auc']:.3f} (cv auc {cv_auc:.3f})")

    avg = np.mean(test_probs, axis=0)
    band = np.where(avg < MEDIUM_CUTOFF, "Low", np.where(avg < HIGH_CUTOFF, "Medium", "High"))
    out["bands"] = {b: {"students": int((band == b).sum()),
                        "actual_dropout_rate": float(y_te.values[band == b].mean())}
                    for b in ["Low", "Medium", "High"]}
    print("Bands on test set:", out["bands"])

    with open(f"{MODEL_DIR}/results.json", "w") as f:
        json.dump(out, f)
    print(f"Saved models and results to ./{MODEL_DIR}/")


if __name__ == "__main__":
    main()
