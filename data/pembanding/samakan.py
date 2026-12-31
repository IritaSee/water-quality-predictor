"""Samakan dataset lain ke format data/dataset_air_final.csv. Kolom yang tidak ada di sumber dikosongkan.

    python data/pembanding/samakan.py
"""
from pathlib import Path

import pandas as pd

DI_SINI = Path(__file__).parent
UTAMA = DI_SINI.parent / "dataset_air_final.csv"
RAW = DI_SINI.parent.parent / "eksperimen_baku_mutu" / "data" / "raw"
ACEH = dict(sep=";", encoding="cp1252", encoding_errors="replace", dtype=str)

utama = pd.read_csv(UTAMA, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def angka(s, nama):  # "'8.38" -> 8.38, "0,5" -> 0.5, "<3.22" -> 3.22
    teks = s.fillna("").astype(str).str.strip().str.lstrip("'")
    out = pd.to_numeric(teks.str.lstrip("<").str.replace(",", "."), errors="coerce")
    gagal = teks[out.isna() & ~teks.isin(["", "-"])]
    if len(gagal):
        print(f"  {nama}: {len(gagal)} nilai tidak terbaca, dikosongkan: {sorted(set(gagal))[:8]}")
    if teks.str.startswith("<").any():
        print(f"  {nama}: {teks.str.startswith('<').sum()} nilai '<x' ditulis sebagai x")
    return out


def baca(file, **kw):
    d = pd.read_csv(RAW / file, **kw)
    d.columns = [" ".join(c.split()) for c in d.columns]
    return d


def geser_balik(d):
    """File pemantauan Aceh: sebagian baris punya satu sel ekstra di posisi 'latitude'."""
    rusak = d["shu"].str.strip().isin(["AIR SUNGAI", "DANAU/SITU"]).to_numpy()
    v = d.to_numpy(dtype=object, copy=True)
    i = d.columns.get_loc("latitude")
    v[rusak, i:-1] = v[rusak, i + 1:]
    print(f"  {rusak.sum()} baris tergeser diperbaiki")
    return pd.DataFrame(v, columns=d.columns)


def samakan(d, sumber, peta, media, lokasi, catatan):
    print(f"{sumber}: {len(d)} baris")
    out = pd.DataFrame("", index=d.index, columns=utama.columns)
    for tujuan, asal in peta.items():
        out[tujuan] = angka(d[asal], f"{sumber}.{asal}")
    out["media"] = media
    out["lokasi"] = lokasi
    out["catatan"] = catatan
    ada = out[["ph", "tds_ppm", "suhu_c"]].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)
    print(f"  dibuang (tanpa pH, TDS, suhu): {(~ada).sum()}")
    return out[ada]


jatim = baca("jawa_timur_2021.csv", dtype=str)
a20 = baca("aceh_sungai_2020_2021.csv", **ACEH)
a23 = geser_balik(baca("aceh_pemantauan_2023_2024.csv", **ACEH))

lain = pd.concat([
    samakan(jatim, "jatim_2021", {"ph": "pH", "suhu_c": "Temperatur", "tds_ppm": "TDS"},
            "", "", "jatim_2021"),
    samakan(a20, "aceh_2020_2021",
            {"ph": "pH", "suhu_c": "Suhu_(0C)", "tds_ppm": "TDS_(mg/L)", "ec25_us": "DHL_(µS/cm)"},
            "sungai", a20["Nama_Sungai"].str.strip(),
            "aceh_2020_2021; tahun " + a20["tahun"] + "; ec25_us=DHL sumber, kompensasi suhu tidak diketahui"),
    samakan(a23, "aceh_2023_2024", {"ph": "pH", "suhu_c": "temperatur_air 0C", "tds_ppm": "TDS (mg/L)"},
            a23["kategori"].str.strip().map({"AIR SUNGAI": "sungai", "DANAU/SITU": "danau"}).fillna(""),
            a23["nama_lokasi"].str.strip(), "aceh_2023_2024; tahun " + a23["tahun"].astype(str)),
], ignore_index=True)

lain.to_csv(DI_SINI / "dataset_lain_format_sama.csv", index=False)
gabung = pd.concat([utama, lain], ignore_index=True)
gabung.to_csv(DI_SINI / "gabungan_dengan_data_utama.csv", index=False)

KOL = ["ph", "suhu_c", "tds_ppm", "ec25_us"]
g = gabung.copy()
g["sumber"] = ["data_utama"] * len(utama) + lain["catatan"].str.split(";").str[0].tolist()
g[KOL] = g[KOL].apply(pd.to_numeric, errors="coerce")
baris = []
for (sumber, media), x in g.groupby(["sumber", "media"], sort=False):
    r = {"sumber": sumber, "media": media, "baris": len(x)}
    for k in KOL:
        r.update({f"{k}_median": x[k].median(), f"{k}_min": x[k].min(), f"{k}_max": x[k].max(),
                  f"{k}_terisi": round(x[k].notna().mean(), 3)})
    baris.append(r)
pd.DataFrame(baris).to_csv(DI_SINI / "perbandingan.csv", index=False)

print(f"\nutama {len(utama)} + lain {len(lain)} = gabungan {len(gabung)}")
kosong = [c for c in utama.columns if (lain[c].astype(str).isin(["", "nan"])).all()]
print("kolom kosong total di data lain:", kosong)
n = lain[["ph", "suhu_c", "tds_ppm"]].apply(pd.to_numeric, errors="coerce")
src = lain["catatan"].str.split(";").str[0]
for nama, m in {"pH di luar 4-10": (n.ph < 4) | (n.ph > 10), "suhu di luar 15-40": (n.suhu_c < 15) | (n.suhu_c > 40),
                "tds < 1": n.tds_ppm < 1, "tds > 5000": n.tds_ppm > 5000}.items():
    print(f"mencurigakan, {nama}: {src[m].value_counts().to_dict()}")
print("duplikat persis (pH, suhu, TDS, sumber, lokasi):",
      lain.duplicated(["ph", "suhu_c", "tds_ppm", "catatan", "lokasi"]).sum())
