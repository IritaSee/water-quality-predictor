"""Deteksi kondisi air tidak wajar terhadap kondisi normal tiap lokasi (median dan MAD)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
MODEL = ROOT / "model_anomali.json"
FITUR = ["ph", "suhu_c", "ec25_us"]
# Sebaran minimum supaya baseline yang sangat stabil tidak membuat alarm palsu. Asumsi, sesuaikan di lapangan.
LANTAI = {"ph": 0.3, "suhu_c": 1.0, "ec25_us": 100.0}
AMBANG = 4.0      # simpangan robust
BERUNTUN = 3      # bacaan tidak wajar berturut-turut sebelum level 2


def bersihkan(d):
    """Buang bacaan rusak (flag invalid dari alat atau pH di luar 0-14)."""
    ok = d["ph"].between(0, 14) & d[FITUR].notna().all(axis=1)
    for flag in ("inv_t", "inv_ph", "inv_ec"):
        if flag in d:
            ok &= d[flag] == 0
    return d[ok]


def bangun_baseline(d):
    base = {}
    for lokasi, g in d.groupby("media"):
        med = g[FITUR].median()
        mad = (g[FITUR] - med).abs().median() * 1.4826
        base[lokasi] = {
            f: {"median": float(med[f]), "sebaran": float(max(mad[f], LANTAI[f]))} for f in FITUR
        }
        base[lokasi]["ec_jenuh"] = bool("tds_over" in g and g["tds_over"].mean() > 0.5)
    return base


def nilai(bacaan, baseline):
    """Kembalikan (skor, fitur paling menyimpang) untuk satu bacaan."""
    z = {f: abs(bacaan[f] - baseline[f]["median"]) / baseline[f]["sebaran"] for f in FITUR}
    penyebab = max(z, key=z.get)
    return z[penyebab], penyebab


class Penilai:
    """Level 0 normal, 1 waspada, 2 tidak wajar (beruntun)."""

    def __init__(self, path=MODEL):
        self.model = json.loads(Path(path).read_text())
        self.hitung = {}

    def __call__(self, perahu, bacaan):
        lokasi = bacaan["lokasi"]
        if lokasi not in self.model["baseline"]:
            raise ValueError(f"belum ada baseline untuk lokasi '{lokasi}'")
        if not 0 <= bacaan["ph"] <= 14:
            raise ValueError("pH di luar 0-14, sensor perlu dicek")
        skor, penyebab = nilai(bacaan, self.model["baseline"][lokasi])
        kunci = (perahu, lokasi)
        self.hitung[kunci] = self.hitung.get(kunci, 0) + 1 if skor > self.model["ambang"] else 0
        n = self.hitung[kunci]
        level = 0 if n == 0 else 1 if n < self.model["beruntun"] else 2
        return {"level": level, "skor": round(float(skor), 2), "penyebab": penyebab if n else None}
