# Prediktor kualitas air untuk perikanan (input: pH, TDS, suhu)

    pip install -r requirements.txt
    python gabung.py   # gabungkan data mentah -> data/gabungan_indonesia.csv
    python latih.py    # bandingkan model -> hasil/perbandingan_model.csv

## Data (659 baris, semua dari Indonesia)
| Sumber | Baris | Asal |
|---|---|---|
| Jawa Timur 2021 | 213 | Kaggle prasetyawidiharsa/dataset-8-fitur-kualitas-air-jawa-timur-indonesia (lisensi: "Other", cek sebelum publikasi) |
| Aceh 2020-2021 | 150 | data.acehprov.go.id, Parameter Kualitas Air Sungai dan Danau |
| Aceh 2023-2024 | 296 | data.acehprov.go.id, Parameter komponen Indeks Kualitas Air |

925 baris mentah. Di file Aceh 2023-2024, 308 baris kolomnya tergeser satu dan diperbaiki otomatis di gabung.py.
Baris tanpa pH, TDS, atau suhu dibuang. Sebagian nilai TDS Aceh sangat kecil (mendekati 0); satuannya perlu dicek ke sumber.

## Label
Memenuhi baku mutu PP 22/2021 Lampiran VI, dihitung HANYA dari DO, BOD, COD, TSS:
- Kelas 2: DO>=4, BOD<=3, COD<=25, TSS<=50
- Kelas 3: DO>=3, BOD<=6, COD<=40, TSS<=100
pH, TDS, suhu tidak dipakai membuat label, jadi model tidak sekadar menghafal aturan.
Label kolom `kelas` asli Jawa Timur tidak dipakai.

## Kesimpulan
Uji acak terlihat lumayan, tetapi pada provinsi/periode yang tidak dilatih performa mendekati menebak.
Model ini BELUM layak dipakai nelayan. Uji acak kemungkinan terbantu karena model mengenali daerah asal data.
Data berasal dari air sungai (sedikit danau); tidak berlaku untuk air laut.
Model tidak dioptimasi (parameter default).
