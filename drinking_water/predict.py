"""Prediksi satu pembacaan: python predict.py --ph 7.2 --turbidity 1.0 --tds 220 --temp 27"""
import argparse, json, math
from pathlib import Path
import joblib, pandas as pd

BUNDLE = joblib.load(Path(__file__).parent / "model.joblib")

def cek_baku_mutu(ph, turbidity, tds, temp, air_temp=None):
    """Parameter fisik + pH air minum, Permenkes 2/2023. Bukan uji kelayakan lengkap."""
    gagal = []
    if not 6.5 <= ph <= 8.5: gagal.append("pH di luar 6,5-8,5")
    if not turbidity < 3: gagal.append("Kekeruhan tidak < 3 NTU")
    if not tds < 300: gagal.append("TDS tidak < 300 mg/L")
    if air_temp is not None and abs(temp - air_temp) > 3: gagal.append("Suhu air beda > 3 C dari udara")
    return gagal

def predict(ph, turbidity, tds, temp, air_temp=None):
    nilai = {"pH": ph, "Turbidity_NTU": turbidity, "TDS_ppm": tds, "Temperature_C": temp}
    if not all(math.isfinite(v) for v in nilai.values()):
        raise ValueError("Pembacaan sensor tidak valid (NaN/inf)")
    if not (0 <= ph <= 14 and turbidity >= 0 and tds >= 0 and -5 <= temp <= 100):
        raise ValueError("Nilai mustahil secara fisik: cek sensor/kalibrasi")
    X = pd.DataFrame([nilai])[BUNDLE["features"]]
    p_poor = float(BUNDLE["model"].predict_proba(X)[0, 1])
    luar = [f for f, (lo, hi) in BUNDLE["ranges"].items() if not lo <= nilai[f] <= hi]
    gagal = cek_baku_mutu(ph, turbidity, tds, temp, air_temp)
    if gagal:
        status = "TIDAK MEMENUHI BAKU MUTU"   # aturan resmi mengalahkan model
    elif p_poor >= 0.5 or luar:
        status = "PERLU DICEK"
    else:
        status = "PARAMETER TERUKUR NORMAL"    # bukan berarti aman diminum (E. coli, logam tak terukur)
    return {"status": status, "model_prob_poor": round(p_poor, 3),
            "pelanggaran": gagal, "di_luar_data_latih": luar}

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for n in ("ph", "turbidity", "tds", "temp"): a.add_argument("--" + n, type=float, required=True)
    a.add_argument("--air-temp", type=float)
    print(json.dumps(predict(**vars(a.parse_args())), indent=2))
