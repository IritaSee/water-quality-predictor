"""Refit baseline dari data sensor sendiri, lalu evaluasi.

    python latih.py                      # pakai data/dataset_air_final.csv
    python latih.py --data data/baru.csv # kolom minimal: media, ulangan, suhu_c, ph, ec25_us
"""
import argparse
import json

import pandas as pd

from model import AMBANG, BERUNTUN, FITUR, MODEL, ROOT, bangun_baseline, bersihkan, nilai

p = argparse.ArgumentParser()
p.add_argument("--data", default=ROOT / "data" / "dataset_air_final.csv")
args = p.parse_args()

mentah = pd.read_csv(args.data)
d = bersihkan(mentah)
print(f"{len(mentah)} baris, {len(mentah) - len(d)} dibuang (bacaan rusak)")


def tandai(g, baseline):
    return sum(nilai(r, baseline)[0] > AMBANG for r in g.to_dict("records")) / len(g)


# Alarm palsu: latih dari ulangan lain, uji pada ulangan yang tidak dilihat.
hasil = []
for u in sorted(d["ulangan"].unique()):
    base = bangun_baseline(d[d["ulangan"] != u])
    for lokasi, g in d[d["ulangan"] == u].groupby("media"):
        if lokasi in base:
            hasil.append({"uji": "alarm_palsu", "baseline": lokasi, "data": lokasi, "ulangan": u,
                          "porsi_ditandai": round(tandai(g, base[lokasi]), 3)})

# Deteksi: air media lain harus ditandai oleh baseline suatu lokasi.
base = bangun_baseline(d)
for lokasi in base:
    for lain, g in d.groupby("media"):
        if lain != lokasi:
            hasil.append({"uji": "deteksi_air_lain", "baseline": lokasi, "data": lain, "ulangan": "semua",
                          "porsi_ditandai": round(tandai(g, base[lokasi]), 3)})

h = pd.DataFrame(hasil)
(ROOT / "hasil").mkdir(exist_ok=True)
h.to_csv(ROOT / "hasil" / "evaluasi_anomali.csv", index=False)
MODEL.write_text(json.dumps({"fitur": FITUR, "ambang": AMBANG, "beruntun": BERUNTUN, "jumlah_data": len(d),
                             "baseline": base}, indent=2))

print("\nAlarm palsu per lokasi (rata-rata 3 ulangan):")
print(h[h.uji == "alarm_palsu"].groupby("baseline").porsi_ditandai.mean().round(3).to_string())
print("\nDeteksi air lain (baris = baseline, kolom = air yang masuk):")
print(h[h.uji == "deteksi_air_lain"].pivot(index="baseline", columns="data", values="porsi_ditandai").fillna("-").to_string())
jenuh = [k for k, v in base.items() if v["ec_jenuh"]]
if jenuh:
    print(f"\nPERINGATAN: EC/TDS jenuh di {', '.join(jenuh)}; perubahan salinitas ke atas tidak akan terlihat.")
print(f"\nModel disimpan ke {MODEL.name}")
