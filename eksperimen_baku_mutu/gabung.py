"""Samakan kolom 3 sumber data Indonesia lalu buat label seragam."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).parent; RAW = ROOT / "data" / "raw"
COLS = ["ph", "tds", "suhu", "do", "bod", "cod", "tss"]

def angka(s):  # "'8.38" -> 8.38, "0,5" -> 0.5, "<3.22" -> 3.22
    return pd.to_numeric(s.astype(str).str.strip().str.lstrip("'<").str.replace(",", "."), errors="coerce")

def geser_balik(d):
    """Di file pemantauan Aceh, ratusan baris punya satu sel ekstra di posisi 'latitude'."""
    if "shu" not in d:
        return d
    rusak = d["shu"].str.strip().isin(["AIR SUNGAI", "DANAU/SITU"])
    v = d.to_numpy(dtype=object, copy=True)
    i = d.columns.get_loc("latitude")
    v[rusak.to_numpy(), i:-1] = v[rusak.to_numpy(), i + 1:]
    print(f"{rusak.sum()} baris tergeser diperbaiki")
    return pd.DataFrame(v, columns=d.columns)

def baca(file, peta, sumber, lokasi, **kw):
    d = pd.read_csv(RAW / file, dtype=str, **kw)
    d.columns = [" ".join(c.split()) for c in d.columns]
    d = geser_balik(d)
    out = pd.DataFrame({k: angka(d[v]) for k, v in peta.items()})
    out["sumber"] = sumber
    out["lokasi"] = d[lokasi].str.strip().str.upper() if lokasi else sumber
    out["kategori"] = d["kategori"].str.strip() if "kategori" in d else "AIR SUNGAI"
    return out

df = pd.concat([
    baca("jawa_timur_2021.csv", dict(zip(COLS, ["pH", "TDS", "Temperatur", "DO", "BOD", "COD", "TSS"])),
         "jatim_2021", None),
    baca("aceh_sungai_2020_2021.csv", dict(zip(COLS, ["pH", "TDS_(mg/L)", "Suhu_(0C)", "Do_(mg/L)", "BOD_(mg/L)", "COD_(mg/L)", "TSS_(mg/L)"])),
         "aceh_2020_2021", "Nama_Sungai", sep=";", encoding="cp1252"),
    baca("aceh_pemantauan_2023_2024.csv", dict(zip(COLS, ["pH", "TDS (mg/L)", "temperatur_air 0C", "DO (mg/L)", "BOD (mg/L)", "COD (mg/L)", "TSS (mg/L)"])),
         "aceh_2023_2024", "nama_lokasi", sep=";", encoding="cp1252", encoding_errors="replace"),
], ignore_index=True)

n0 = len(df)
df = df.dropna(subset=COLS)
n1 = len(df)
df = df[df.ph.between(3, 11) & df.suhu.between(10, 45) & (df.tds > 0) & df["do"].between(0, 20)]
n2 = len(df)
df = df.drop_duplicates(subset=COLS + ["sumber"])
print(f"baris awal {n0}, lengkap {n1}, masuk akal {n2}, tanpa duplikat {len(df)}")

# PP 22/2021 Lampiran VI. Label HANYA dari parameter yang tidak diukur sensor.
for kelas, (do, bod, cod, tss) in {2: (4, 3, 25, 50), 3: (3, 6, 40, 100)}.items():
    df[f"memenuhi_kelas{kelas}"] = ((df["do"] >= do) & (df.bod <= bod) & (df.cod <= cod) & (df.tss <= tss)).astype(int)
df.to_csv(ROOT / "data" / "gabungan_indonesia.csv", index=False)
