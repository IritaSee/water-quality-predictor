"""Klasifikasi kualitas air (baik / cukup / buruk) dengan model dari latih_kualitas.py.

Dilatih pada air sungai. Tidak berlaku untuk air laut. Bukan pengganti uji lab.
"""
from functools import lru_cache

import joblib
import pandas as pd

from model import ROOT

MODEL_Q = ROOT / "model_kualitas.joblib"
FITUR_Q = ["ph", "tds", "suhu"]
KELAS = ["baik", "cukup", "buruk"]


@lru_cache
def _muat():
    return joblib.load(MODEL_Q)


def periksa(bacaan):
    if bacaan["lokasi"].startswith("laut"):
        return "tidak dinilai (air laut)"
    paket = _muat()
    # TDS kira-kira setengah EC, sama seperti kolom tds_ppm pada data alat.
    x = {"ph": bacaan["ph"], "tds": bacaan["ec25_us"] / 2, "suhu": bacaan["suhu_c"]}
    kelas = paket["model"].predict(pd.DataFrame([x])[FITUR_Q])[0]
    luar = [f for f in FITUR_Q if not paket["rentang"][f][0] <= x[f] <= paket["rentang"][f][1]]
    return f"{kelas} (tidak bisa dipercaya: {', '.join(luar)} di luar data latih)" if luar else str(kelas)
