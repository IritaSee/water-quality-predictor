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

## Deep learning

`deep.py` (PyTorch, CPU, 5x5 CV). Balanced accuracy, belum di-tuning:

| Model | Kelas 2 acak | Kelas 2 daerah baru | Kelas 3 acak | Kelas 3 daerah baru |
|---|---|---|---|---|
| DeepMLP | 69,4 | 59,4 | 70,6 | 49,9 |
| ResNet | 69,7 | 60,6 | 71,6 | 51,6 |
| FT-Transformer | 70,3 | 59,2 | 72,3 | 53,6 |
| Gradient Boosting (`latih.py`) | 74,0 | 61,1 | 83,2 | 51,9 |

Kesimpulan: deep learning belum mengalahkan Gradient Boosting pada uji acak.

### TensorFlow di Mac (Apple Silicon, GPU Metal)

    bash run_mac.sh            # latih di GPU lalu di CPU sebagai pembanding
    bash run_mac.sh --ulang 5  # 5x5 CV seperti latih.py (lebih lama)

Default `deep_tf.py` memakai 1x 5-fold, jadi angkanya tidak persis sebanding dengan tabel di atas.
