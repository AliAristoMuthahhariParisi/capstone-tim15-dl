# Capstone Deep Learning — Tim 15 (Satu Kasus, Empat Jalur Model)

Repositori resmi **Tim 15** untuk mata kuliah **Capstone Deep Learning** (Program Studi Sains Data, Institut Teknologi Sumatera / ITERA) pada **Data Science Workbench**.

## Anggota Tim & Jalur Model

| NIM | Nama | Jalur Model | Arsitektur Utama | Peran Tim |
|---|---|---|---|---|
| 122450021 | Lisa Diani Amelia | 	l (Transfer Learning) | MobileNetV2 (*partial freezing* + masker spektrogram 2D) | Integrator & Pemelihara Repo |
| 123450074 | Lutfia | cnn (Convolutional Neural Network) | CNN 2D spektrogram + kepala masker | Penjaga Data & Evaluasi |
| 123450082 | Nayla | e (Autoencoder) | Small U-Net Autoencoder 2-Kanal (*Direct SI-SDR*) | Arsitek Model & Baseline Wiener |
| 123450088 | Ali Aristo Muthahhari Parisi | 
nn (Recurrent Neural Network) | LSTM + kepala masker spektrogram | Ketua Tim |

## Struktur Repositori

- src/common/: modul evaluasi baku (evaluate, split, manifest, aseline)
- src/protokol/: protokol data tim terbekukan (data.py, pemotong.py, PROTOKOL.md)
- models/<nim>/: implementasi 
un.py dan catatan.md tiap anggota
- 
esults/<nim>/: artefak hasil resmi (metrics.json, pred_val.npy, eksperimen/)
- 
eports/: tabel komparasi otomatis (hasil_komparasi.md), laporan individu & tim
- 	ests/: pengujian otomatis protokol data (	est_protokol.py)
- AI_LOG.md: log transparan pemakaian AI seluruh anggota tim
- 
un_all.py: skrip reproduksi 1 perintah untuk evaluasi multi-seed dan komparasi

## Cara Reproduksi (Satu Perintah)

1. Instalasi dependensi: pip install -r requirements.txt
2. Jalankan seluruh jalur model & rakit tabel komparasi 3 seed: python run_all.py --seeds 1 2 3
3. Rakit ulang tabel tanpa melatih ulang: python run_all.py --rakit-saja --seeds 1 2 3
4. Jalankan jalur TL mandiri: python models/122450021/run.py --seed 1

## Ringkasan Komparasi Sprint 2 (Rerata ± Simpangan Baku, 3 Seed)

Seluruh evaluasi dijalankan pada data primer sesi meja yang terverifikasi seragam (data_hash: a565707907851999be537f7e1272a55d) dengan validasi lintas-penutur (*speaker-independent*).

| NIM | Jalur | val_acc (Rerata ± SB) | val_macro_f1 / ΔSI-SDR (Rerata ± SB) | Rerata Durasi (s) | Perangkat |
|---|---|---:|---:|---:|---|
| aseline | wiener_baseline | 0.0000 ± 0.0000 (perintah) | SI-SDR -0.2854 ± 0.0609 dB | 2.3 | cpu laptop |
| 122450021 | 	l (MobileNetV2) | **0.1083 ± 0.0289** | **0.1056 ± 0.0330** | 159.9 | cpu laptop |
| 123450074 | cnn (CNN 2D) | **0.0917 ± 0.0520** | **0.0838 ± 0.0388** | 39.6 | cpu laptop |
| 123450082 | e (Small U-Net AE) | 0.0000 ± 0.0000 (perintah) | SI-SDR -0.2396 ± 0.0288 dB | 122.8 | cpu laptop |
| 123450088 | 
nn (LSTM) | **0.1167 ± 0.0289** | **0.0994 ± 0.0137** | 11.7 | cpu laptop |

Lisensi: MIT.
