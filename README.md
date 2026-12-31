# Pemantau kondisi air untuk perahu nelayan

Server menerima pH, suhu, dan EC dari node perahu, lalu menandai kondisi yang tidak wajar dibanding baseline lokasi itu.

    pip install -r requirements.txt
    python latih.py                 # refit dari data/dataset_air_final.csv -> model_anomali.json
    python latih_kualitas.py        # klasifikasi kualitas air -> model_kualitas.joblib
    python putar_ulang.py           # putar data rekaman ke dashboard, tanpa alat
    MQTT_PREFIX=nama-unik python server.py   # kalau node sudah mengirim data
    streamlit run dashboard.py

## Kualitas air
`python latih_kualitas.py` -> `model_kualitas.joblib`. Kelas baik / cukup / buruk dari pH, TDS, suhu.
Label dari hasil lab data publik air sungai (`data/data_berlabel_lab.csv`), karena data alat belum punya hasil lab.
Hasil ditandai "tidak bisa dipercaya" kalau input di luar rentang data latih. Air laut tidak dinilai.
Deep learning (pembanding, belum mengalahkan Gradient Boosting di uji acak): `bash run_mac.sh`,
hasil di `hasil/evaluasi_deep_learning.csv`. Tidak dipakai server.

Prediksi ada tidaknya ikan menyusul setelah data tangkapan ada.

## Refit dengan data baru
Kolom minimal: `media` (nama lokasi), `ulangan` (minimal 2), `suhu_c`, `ph`, `ec25_us`.
Kalau ada, `inv_*` dipakai untuk membuang bacaan rusak dan `tds_over` untuk peringatan sensor jenuh.
Restart server.py setelah refit.

## Model
Jarak tiap fitur dari median, dibagi sebaran (MAD, dengan batas minimum). Ambang 4.
Level 1 jika melewati ambang, level 2 jika 3 kali berturut-turut. Tidak ada label aman/tidak aman.

## Hasil (1.200 bacaan, 4 media, 3 ulangan; `hasil/evaluasi_anomali.csv`)
- Alarm palsu pada ulangan yang tidak dilatih: 0 sampai 1,7%. Ulangan diambil di hari yang sama, jadi di lapangan kemungkinan lebih tinggi.
- Air keran terbedakan dari semua baseline (100%).
- Baseline laut TIDAK bisa membedakan air sungai ikan (0 sampai 28%). Sensor TDS jenuh.

## Keterbatasan
- pH keran dan sungai meleset sekitar 1,5 dari pembanding; kalibrasi ulang lalu refit.
- Belum ada firmware node dan receiver.
- broker.hivemq.com adalah broker publik: siapa pun yang tahu topiknya bisa membaca data dan mengirim data palsu. Untuk pemakaian nyata pakai broker dengan login dan TLS.

`ditunda/` berisi bagian yang belum dikerjakan (GPS, catatan tangkapan ikan).
`eksperimen_baku_mutu/` berisi percobaan lama (klasifikasi baku mutu dari data publik), hanya datanya yang dipakai lagi (disalin ke `data/`).
