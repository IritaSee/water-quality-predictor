"""Latih prediktor kualitas air dari 4 sensor. Jalankan: python train.py"""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
FEATURES = ["pH", "Turbidity_NTU", "TDS_ppm", "Temperature_C"]

df = pd.read_csv(ROOT / "data" / "water_quality_rural.csv")
X = df[FEATURES]
y = (df["Water_Quality"] == "Poor").astype(int)  # 1 = Poor, 0 = Good/Moderate (Good cuma 10 sampel)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "baseline_mayoritas": DummyClassifier(),
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")),
    "random_forest": RandomForestClassifier(300, class_weight="balanced", min_samples_leaf=2, random_state=0),
    "gradient_boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
scores = {}
for name, m in models.items():
    s = cross_validate(m, Xtr, ytr, cv=cv, scoring=["accuracy", "balanced_accuracy", "f1_macro"])
    scores[name] = {k[5:]: round(float(v.mean()), 3) for k, v in s.items() if k.startswith("test_")}
    print(f"{name:20s} {scores[name]}")

best = max((n for n in models if n != "baseline_mayoritas"), key=lambda n: scores[n]["balanced_accuracy"])
model = models[best].fit(Xtr, ytr)  # test set hanya dipakai sekali, setelah model dipilih
pred = model.predict(Xte)
report = {
    "model": best, "cv": scores,
    "test_n": len(yte),
    "test_accuracy": round(float((pred == yte).mean()), 3),
    "test_balanced_accuracy": round(float(balanced_accuracy_score(yte, pred)), 3),
    "confusion_matrix [baris=asli, kolom=prediksi; 0=tidak Poor,1=Poor]": confusion_matrix(yte, pred).tolist(),
}
print(json.dumps({k: v for k, v in report.items() if k != "cv"}, indent=1))
print(classification_report(yte, pred, target_names=["Tidak Poor", "Poor"]))

joblib.dump({"model": model, "features": FEATURES,
             "ranges": {f: [float(X[f].min()), float(X[f].max())] for f in FEATURES}}, ROOT / "model.joblib")
(ROOT / "metrics.json").write_text(json.dumps(report, indent=1))
