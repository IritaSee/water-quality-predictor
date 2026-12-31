"""Latih model "kemungkinan ada ikan" dari catatan tangkapan. Butuh data lapangan; tidak ada data contoh.

Isi data/log_tangkapan.csv, satu baris per kali menebar jaring atau memancing, TERMASUK yang kosong:
trip,waktu,lat,lon,suhu_c,ph,ec25_us,ada_ikan(0/1)
"""
import sys

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from model import FITUR, ROOT

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "log_tangkapan.csv")
d = d.dropna(subset=[*FITUR, "ada_ikan", "trip"])
jumlah = d["ada_ikan"].value_counts()
if jumlah.get(0, 0) < 30 or jumlah.get(1, 0) < 30 or d["trip"].nunique() < 5:
    sys.exit(f"Data belum cukup: ada ikan {jumlah.get(1, 0)}, kosong {jumlah.get(0, 0)}, trip {d['trip'].nunique()} "
             "(minimal 30, 30, 5).")

X, y = d[FITUR], d["ada_ikan"].astype(int)
cv = GroupKFold(5)  # diuji pada trip yang tidak dilatih
for nama, m in [("Tebak mayoritas", DummyClassifier(strategy="prior")),
                ("Random Forest", RandomForestClassifier(300, min_samples_leaf=5, random_state=0))]:
    p = cross_val_predict(m, X, y, groups=d["trip"], cv=cv, method="predict_proba")[:, 1]
    print(f"{nama:16s} balanced_acc={balanced_accuracy_score(y, p >= 0.5):.3f} auc={roc_auc_score(y, p):.3f}")
joblib.dump(m.fit(X, y), ROOT / "model_ikan.joblib")
print("Disimpan ke model_ikan.joblib. Pakai hanya kalau jelas lebih baik dari tebak mayoritas.")
