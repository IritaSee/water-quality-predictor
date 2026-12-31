# Prediktor Kualitas Air dari Sensor IoT (prototipe)

Input: pH, kekeruhan (NTU), TDS (ppm), suhu (C). Output: status + probabilitas "Poor".

## Jalankan
    pip install -r requirements.txt
    python train.py
    python predict.py --ph 7.2 --turbidity 1.0 --tds 220 --temp 27
    uvicorn server:app --host 0.0.0.0 --port 8000

ESP32: buka `esp32/water_quality.ino`, isi WiFi dan IP laptop. Sketch BELUM diuji di perangkat.
API tanpa autentikasi: pakai hanya di jaringan lokal.

## Cara kerja
1. Model ML (Random Forest) memperkirakan peluang label "Poor".
2. Aturan baku mutu air minum Permenkes 2/2023: pH 6,5-8,5; kekeruhan < 3 NTU; TDS < 300 mg/L;
   suhu air = suhu udara +/- 3 C (hanya jika air_temp dikirim). Pelanggaran mengalahkan model.

## Hasil (lihat metrics.json), test 90 sampel
- Model saja: akurasi 94,4% (tebak mayoritas 80%), balanced accuracy 96,5%.
  5 dari 72 sampel Poor lolos dari model; kelimanya tertangkap aturan.
- Model + aturan: 0 dari 72 sampel Poor berstatus normal; 13 dari 15 Moderate ditandai tidak memenuhi.

## Batasan (wajib ditulis di laporan/paper)
- Data: Kaggle `muhammadhussnain09/water-quality-classification-for-rural-areas` (450 baris, lisensi CC0).
  Indikasi kuat data sintetis: antar-fitur hampir tidak berkorelasi, rasio konduktivitas/TDS 0,07-26.
  Label tampak berbasis ambang, jadi skor tinggi TIDAK membuktikan performa di lapangan.
- Tidak mengukur E. coli, coliform, logam berat, nitrat. "Normal" bukan berarti aman diminum.
- Kaggle `water-potability` tidak dipakai: dengan pH+TDS+turbidity akurasi 57-60% < mayoritas 61%.

## Langkah lanjut
Kalibrasi sensor, kumpulkan data sendiri dengan label uji lab, latih ulang.
Kandidat data IoT asli (belum diperiksa isinya, unduh manual):
https://data.mendeley.com/datasets/575ctg3nnr/1
