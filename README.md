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

## Inferensi (artefak ONNX)

Jalur yang dipilih untuk inferensi: **Autoencoder (Small U-Net 2-kanal, `models/123450082/`)**.

Alasan pemilihan (bukan hanya metrik tertinggi):

1. **Sesuai tujuan purwarupa** di kartu: keluarannya "gelombang/spektrum lebih bersih".
   Hanya AE yang mengeluarkan sinyal bersih; tiga jalur lain mengeluarkan kelas perintah.
2. **Paling ringan**: 7.979 parameter, artefak ONNX **34,19 KB** - terkecil di repo
   (RNN 111,2 KB, CNN dan TL belum punya ONNX).
3. **Kualitas pembersihan terbaik di tim**: rerata 3 seed DeltaSI-SDR **-0,24 dB**
   (AE), dibanding Wiener -0,29 dB.
4. **Latensi memadai**: median **11-13 ms** untuk inferensi ONNX dan **19-24 ms**
   end-to-end (STFT + model + iSTFT) per klip 3 detik di CPU laptop.

Catatan akurasi: AE bukan pengklasifikasi, sehingga `akurasi_perintah` di
`results/123450082/metrics.json` bernilai **0**. Ukuran kualitas yang dipakai karena itu
adalah **DeltaSI-SDR**, dan itulah angka yang dibandingkan saat memilih jalur.

Kelemahan yang harus dinyatakan: DeltaSI-SDR masih **negatif**. Artinya AE belum berhasil
membersihkan sinyal pada data sesi ini - ia cenderung sedikit menurunkan kualitas.
Penyebabnya sama dengan catatan di `models/123450088/catatan.md` bagian 6: bising
kipas/pompa di rekaman sesi nyaris tidak terekam, sehingga tidak ada pola bising yang
bisa dipelajari.

| Item | Nilai |
|---|---|
| Artefak | `models/123450082/ae_final.onnx` (sudah ada, tidak diekspor ulang) |
| Ukuran | **34,19 KB** |
| Parameter | 7.979 |
| Masukan ONNX | `fitur_spektrogram` [batch, 2, 256, time] |
| Keluaran ONNX | `ratio_mask` [batch, 1, 256, time] |
| Latensi ONNX (median) | **11-13 ms** per klip 3 detik, 1 inti CPU |
| Latensi end-to-end (median) | **19-24 ms** (STFT + ONNX + iSTFT), 1 inti CPU |
| DeltaSI-SDR rerata 3 seed | **-0,24 dB** (lihat `results/123450082/metrics.json`) |

```bash
python models/123450088/inferensi_ae.py              # ukuran + latensi + 5 contoh
python models/123450088/inferensi_ae.py --latensi 100
```

### Contoh inferensi pada data validasi (P05, bukan data uji)

Lima contoh, masing-masing berupa campuran sintetis (label bersih + bising meja pada
SNR -5/0/+5 dB). Kolom **Label** adalah sinyal bersih acuan; kolom **Prediksi** adalah
keluaran AE untuk campuran yang sama. Angka di kedua kolom adalah SI-SDR terhadap label
bersih, jadi keduanya mengukur "prediksi vs label" pada kondisi sebelum dan sesudah
pembersihan.

| No | Penutur | SNR (dB) | Label bersih = acuan | SI-SDR masukan (campuran vs label) | SI-SDR prediksi (keluaran AE vs label) | DeltaSI-SDR |
|---|---|---|---|---|---|---|
| 1 | P05 | -5 | sinyal bersih P05 | -6,50 | -7,59 | -1,09 |
| 2 | P05 | 0 | sinyal bersih P05 | 0,04 | -1,05 | -1,09 |
| 3 | P05 | 5 | sinyal bersih P05 | 4,79 | 4,07 | -0,73 |
| 4 | P05 | -5 | sinyal bersih P05 | -7,00 | -6,80 | +0,20 |
| 5 | P05 | 0 | sinyal bersih P05 | 0,07 | -2,94 | -3,01 |

Hanya 1 dari 5 contoh membaik (+0,20 dB); sisanya menurun. Ini konsisten dengan
DeltaSI-SDR rerata -0,24 dB: **AE belum layak dipakai sebagai pembersih pada data ini**,
meskipun secara ukuran dan latensi ia pilihan paling ringan.

Untuk memutar audio sebelum/sesudah secara langsung, `results/contoh_inferensi/` memuat
dua WAV contoh P05 (sebelum = 4 detik utuh, sesudah = 3 detik setelah koreksi protokol).

Catatan batas: karena AE belum berhasil, angka di atas dilaporkan apa adanya sebagai
bukti pemilihan jalur, bukan sebagai klaim keberhasilan.

Lisensi: MIT.
