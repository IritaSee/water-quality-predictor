"""Deep learning (PyTorch) dengan data dan cara uji yang sama seperti latih.py. Tanpa tuning."""
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
df = pd.read_csv(ROOT / "data" / "gabungan_indonesia.csv")
X = df[["ph", "tds", "suhu"]].to_numpy(float)
X[:, 1] = np.log1p(X[:, 1])  # TDS sangat miring (0 sampai puluhan ribu)
torch.set_num_threads(2)

def blok(i, o):
    return nn.Sequential(nn.Linear(i, o), nn.BatchNorm1d(o), nn.ReLU(), nn.Dropout(0.2))

class DeepMLP(nn.Module):
    def __init__(s):
        super().__init__(); s.net = nn.Sequential(blok(3, 64), blok(64, 64), blok(64, 32), nn.Linear(32, 1))
    def forward(s, x): return s.net(x).squeeze(1)

class ResNet(nn.Module):
    def __init__(s, d=64):
        super().__init__(); s.awal = nn.Linear(3, d)
        s.blok = nn.ModuleList([nn.Sequential(blok(d, d), nn.Linear(d, d)) for _ in range(3)])
        s.akhir = nn.Linear(d, 1)
    def forward(s, x):
        h = s.awal(x)
        for b in s.blok: h = h + b(h)
        return s.akhir(torch.relu(h)).squeeze(1)

class FTTransformer(nn.Module):
    def __init__(s, d=32):
        super().__init__()
        s.w = nn.Parameter(torch.randn(3, d) * 0.1); s.b = nn.Parameter(torch.randn(3, d) * 0.1)
        s.cls = nn.Parameter(torch.zeros(1, 1, d))
        lapis = nn.TransformerEncoderLayer(d, 4, d * 2, 0.1, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(lapis, 2, enable_nested_tensor=False); s.akhir = nn.Linear(d, 1)
    def forward(s, x):
        t = x.unsqueeze(2) * s.w + s.b
        t = torch.cat([s.cls.expand(len(x), -1, -1), t], 1)
        return s.akhir(s.enc(t)[:, 0]).squeeze(1)

def latih_prediksi(kelas_model, Xtr, ytr, Xte, seed=0, epochs=150):
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr)
    a = torch.tensor(sc.transform(Xtr), dtype=torch.float32); b = torch.tensor(ytr, dtype=torch.float32)
    m = kelas_model(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    loss = nn.BCEWithLogitsLoss()
    m.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(a)).split(64):
            if len(idx) < 2: continue
            opt.zero_grad(); loss(m(a[idx]), b[idx]).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(sc.transform(Xte), dtype=torch.float32))).numpy()

def metrik(y, p):
    pred = (p >= 0.5).astype(int)
    return [accuracy_score(y, pred), balanced_accuracy_score(y, pred), f1_score(y, pred, average="macro"), roc_auc_score(y, p)]

if __name__ == "__main__":
    NAMA = ["akurasi", "balanced_acc", "f1_macro", "auc"]
    f = ROOT / "hasil" / "perbandingan_deep_learning.csv"
    hasil = pd.read_csv(f).to_dict("records") if f.exists() else []  # lanjutkan run sebelumnya
    selesai = {(r["kelas"], r["model"]) for r in hasil if str(r["uji"]).startswith("daerah_baru")}
    for kelas in (2, 3):
        y = df[f"memenuhi_kelas{kelas}"].to_numpy()
        for M in (DeepMLP, ResNet, FTTransformer):
            if (kelas, M.__name__) in selesai: continue
            acak = [metrik(y[te], latih_prediksi(M, X[tr], y[tr], X[te], i))
                    for i, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y))]
            hasil.append({"kelas": kelas, "uji": "acak_5fold", "model": M.__name__, **dict(zip(NAMA, np.mean(acak, 0).round(3)))})
            for s, (tr, te) in zip(sorted(df.sumber.unique()), LeaveOneGroupOut().split(X, y, df.sumber)):
                r = np.mean([metrik(y[te], latih_prediksi(M, X[tr], y[tr], X[te], k)) for k in range(3)], 0)
                hasil.append({"kelas": kelas, "uji": f"daerah_baru:{s}", "model": M.__name__, **dict(zip(NAMA, r.round(3)))})
            pd.DataFrame(hasil).to_csv(ROOT / "hasil" / "perbandingan_deep_learning.csv", index=False)
            g = pd.DataFrame(hasil); g = g[(g.kelas == kelas) & (g.model == M.__name__)]
            print(kelas, M.__name__, "acak", g.iloc[0][NAMA].to_dict(), "| daerah baru", g.iloc[1:][NAMA].mean().round(3).to_dict(), flush=True)
    pd.DataFrame(hasil).to_csv(ROOT / "hasil" / "perbandingan_deep_learning.csv", index=False)
