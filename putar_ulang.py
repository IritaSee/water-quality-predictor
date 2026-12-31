"""Putar data rekaman lewat model dan ambang kualitas, hasilnya tampil di dashboard.

    python putar_ulang.py                 # tiap media dinilai dengan baseline-nya sendiri
    python putar_ulang.py --baseline sungai_ikan   # semua media dinilai sebagai sungai_ikan
"""
import argparse
import csv
from datetime import datetime

import pandas as pd

from kualitas import periksa
from model import FITUR, ROOT, Penilai, bersihkan

LOG = ROOT / "data" / "log_server.csv"
KOLOM = ["waktu", "perahu", "lokasi", *FITUR, "level", "skor", "penyebab", "kualitas"]

p = argparse.ArgumentParser()
p.add_argument("--baseline")
args = p.parse_args()

penilai = Penilai()
d = bersihkan(pd.read_csv(ROOT / "data" / "dataset_air_final.csv"))
with LOG.open("w", newline="") as f:
    w = csv.DictWriter(f, KOLOM, extrasaction="ignore")
    w.writeheader()
    for r in d.to_dict("records"):
        bacaan = {**r, "lokasi": args.baseline or r["media"]}
        perahu = f"rekaman-{r['media']}"
        hasil = penilai(perahu, bacaan)
        w.writerow({**bacaan, **hasil, "kualitas": periksa(bacaan), "perahu": perahu,
                    "waktu": datetime.fromisoformat(r["waktu_pc"]).isoformat(timespec="seconds")})

h = pd.read_csv(LOG)
print(h.groupby("perahu")["level"].value_counts(normalize=True).unstack(fill_value=0).round(3).to_string())
print(f"\nDitulis ke {LOG.name}. Jalankan: streamlit run dashboard.py")
