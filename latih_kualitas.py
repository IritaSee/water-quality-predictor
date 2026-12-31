"""Latih klasifikasi kualitas air (input pH, TDS, suhu).

Label dari hasil lab (DO, BOD, COD, TSS; PP 22/2021) pada data publik air sungai:
  baik  = memenuhi kelas 2
  cukup = hanya memenuhi kelas 3
  buruk = tidak memenuhi kelas 3
Data sensor sendiri tidak punya hasil lab, jadi tidak bisa dipakai melatih.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

from kualitas import FITUR_Q, KELAS, MODEL_Q
from model import ROOT

d = pd.read_csv(ROOT / "data" / "data_berlabel_lab.csv")
X = d[FITUR_Q]
y = pd.Series(np.select([d["memenuhi_kelas2"] == 1, d["memenuhi_kelas3"] == 1], ["baik", "cukup"], "buruk"))
MODELS = {
    "Tebak mayoritas": DummyClassifier(),
    "Random Forest": RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=0),
    "Extra Trees": ExtraTreesClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=0),
    "Gradient Boosting": GradientBoostingClassifier(random_state=0),
}


def uji(m, splits):
    skor = []
    for tr, te in splits:
        skor.append(balanced_accuracy_score(y.iloc[te], m.fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])))
    return float(np.mean(skor))


hasil = []
for nama, m in MODELS.items():
    acak = np.mean([uji(m, StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)) for s in range(5)])
    baru = uji(m, LeaveOneGroupOut().split(X, y, d["sumber"]))
    hasil.append({"model": nama, "acak": round(float(acak), 3), "daerah_baru": round(baru, 3)})
h = pd.DataFrame(hasil).sort_values("acak", ascending=False)
(ROOT / "hasil").mkdir(exist_ok=True)
h.to_csv(ROOT / "hasil" / "evaluasi_kualitas.csv", index=False)
print(f"{len(d)} sampel: {y.value_counts().to_dict()}")
print("Balanced accuracy (3 kelas, menebak = 0.333):")
print(h.to_string(index=False))

nama = h.iloc[0]["model"]
m = MODELS[nama]
pred = np.empty(len(y), dtype=object)
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
    pred[te] = m.fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
print(f"\nConfusion matrix {nama} (baris = lab, kolom = prediksi):")
print(pd.DataFrame(confusion_matrix(y, pred, labels=KELAS), KELAS, KELAS).to_string())
joblib.dump({"model": m.fit(X, y), "rentang": {f: (float(X[f].quantile(0.025)), float(X[f].quantile(0.975))) for f in FITUR_Q}},
            MODEL_Q)
print(f"\nDisimpan: {MODEL_Q.name} ({nama}); rentang data latih:", {f: (round(float(X[f].quantile(.025)), 1), round(float(X[f].quantile(.975)), 1)) for f in FITUR_Q})
