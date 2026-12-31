"""Bandingkan model tanpa optimasi (parameter default) dengan input pH, TDS, suhu."""
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, LeaveOneGroupOut

ROOT = Path(__file__).parent; (ROOT / "hasil").mkdir(exist_ok=True)
df = pd.read_csv(ROOT / "data" / "gabungan_indonesia.csv")
X = df[["ph", "tds", "suhu"]]
S = lambda m: make_pipeline(StandardScaler(), m)
MODELS = {
    "Tebak mayoritas": DummyClassifier(),
    "Logistic Regression": S(LogisticRegression()),
    "Naive Bayes": GaussianNB(),
    "KNN": S(KNeighborsClassifier()),
    "SVM (RBF)": S(SVC()),
    "Decision Tree": DecisionTreeClassifier(random_state=0),
    "Random Forest": RandomForestClassifier(random_state=0),
    "Extra Trees": ExtraTreesClassifier(random_state=0),
    "Gradient Boosting": GradientBoostingClassifier(random_state=0),
    "Neural Net (MLP)": S(MLPClassifier(max_iter=2000, random_state=0)),
}

def nilai(model, y, splits):
    rows = []
    for tr, te in splits:
        model.fit(X.iloc[tr], y.iloc[tr])
        p = model.predict(X.iloc[te])
        s = model.predict_proba(X.iloc[te])[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X.iloc[te])
        rows.append([accuracy_score(y.iloc[te], p), balanced_accuracy_score(y.iloc[te], p),
                     f1_score(y.iloc[te], p, average="macro"), roc_auc_score(y.iloc[te], s)])
    return pd.DataFrame(rows, columns=["akurasi", "balanced_acc", "f1_macro", "auc"])

hasil = []
for kelas in (2, 3):
    y = df[f"memenuhi_kelas{kelas}"]
    for nama, m in MODELS.items():
        acak = nilai(m, y, RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y)).mean()
        hasil.append({"kelas": kelas, "uji": "acak_5fold", "model": nama, **acak.round(3)})
        loso = nilai(m, y, LeaveOneGroupOut().split(X, y, df.sumber))
        for sumber, r in zip(sorted(df.sumber.unique()), loso.to_dict("records")):
            hasil.append({"kelas": kelas, "uji": f"daerah_baru:{sumber}", "model": nama, **{k: round(v, 3) for k, v in r.items()}})
h = pd.DataFrame(hasil); h.to_csv(ROOT / "hasil" / "perbandingan_model.csv", index=False)
for kelas in (2, 3):
    g = h[h.kelas == kelas]
    print(f"\n=== Kelas {kelas}: {df[f'memenuhi_kelas{kelas}'].mean():.1%} sampel memenuhi ===")
    a = g[g.uji == "acak_5fold"].set_index("model")[["akurasi", "balanced_acc", "f1_macro", "auc"]]
    a["balanced_acc_daerah_baru"] = g[g.uji != "acak_5fold"].groupby("model").balanced_acc.mean().round(3)
    a["auc_daerah_baru"] = g[g.uji != "acak_5fold"].groupby("model").auc.mean().round(3)
    print(a.sort_values("balanced_acc", ascending=False).to_string())
print(h[(h.kelas == 2) & (h.model == "Random Forest")].to_string(index=False))
