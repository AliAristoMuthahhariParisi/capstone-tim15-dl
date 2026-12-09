# Catatan Desain Model: Autoencoder (Jalur AE) & Pembanding Non-DL
**Nama:** Nayla Salsabila Fathianisa  
**NIM:** 123450082  

---

## Sprint 1 — Desain Awal Jalur AE

### 1. Arsitektur Model
- **Model yang digunakan:** Small U-Net Autoencoder (CNN 2D).
- **Alasan pemilihan:** Model ini menggunakan struktur *Encoder-Decoder*, terdiri dari 2 lapis konvolusi untuk menyusutkan data, dan 2 lapis dekonvolusi untuk mengembalikannya ke bentuk semula. Desain ini dipilih karena cukup ringan namun tetap efisien untuk mengenali pola penting dari gambar spektrogram berdurasi 4 detik. Nantinya, fitur yang berhasil disusutkan ini bisa digunakan untuk mengukur skor anomali.

### 2. Optimizer dan Fungsi Loss
- **Optimizer:** Menggunakan AdamW dengan *learning rate* 1e-3 dan *weight decay* 1e-4. Pengaturan ini dipilih agar proses pelatihan berjalan stabil dan model tidak cepat menghafal data latih (*overfitting*).
- **Loss Function:** Menggunakan *Mean Squared Error* (MSE). Autoencoder dilatih untuk membangun ulang gambar agar semirip mungkin dengan aslinya. Oleh karena itu, MSE sangat cocok untuk menghitung jarak perbedaan antara hasil rekonstruksi dengan input awal.

### 3. Hyperparameter dan Regularisasi
- Pada Sprint 1 ini, pengaturan yang digunakan menggunakan standar awal, yaitu *learning rate* 1e-3 dan 50 *epoch*.
- Pencarian parameter terbaik (*hyperparameter tuning*) dan pengujian variasi *layer* lebih lanjut akan ditargetkan pada Sprint 2.

### 4. Hasil Evaluasi Data Primer (Sprint 1)
- Autoencoder bukan model pengklasifikasi, jadi metrik akurasi perintah bernilai 0.0 bukanlah ukuran yang tepat atau sebuah *error*.
- Ukuran performa yang benar adalah SI-SDR, dan pada pengujian Seed 1 hasilnya **−0.76 dB**. Nilai negatif ini menunjukkan bahwa model belum berhasil merekonstruksi suara menjadi lebih bersih.
- Kemungkinan besar hal ini terjadi karena bising latar (seperti kipas/pompa) di rekaman sesi meja ini terlalu lemah atau data aslinya memang sudah sangat bersih, sehingga *autoencoder* yang dipaksa mencari dan membuang bising justru merusak sedikit sinyal aslinya.
- Penggunaan skema penilaian manual metrik di `metrics.json` ini bersifat sementara. Pembuatan *pipeline* penilaian metrik SI-SDR yang terpusat dan perbaikan strategi data masuk ke dalam target Sprint 2.

---

## Sprint 2 — Task #23: Pembanding Non-DL (Wiener Filter)

- **Protokol evaluasi:** Menggunakan data validasi `P05` Sprint 1 apa adanya (`n_val = 40` baris: 10 klip ucapan bersih 3 detik + 27,0 detik pool bising mesin asli; data uji `P06` tidak disentuh).
- **Kunci validasi (`data_hash`):** `a565707907851999be537f7e1272a55d` (cocok dengan `data/MANIFEST.json` + `split:2026`).
- **Parameter dibekukan dari validasi:** `alpha = 0.25`, `beta = 0.05`, estimasi PSD bising dari 15% frame berenergi terendah (`energi_rendah`), *smoothing* temporal 3 frame. Nilai `alpha` dibekukan dan tidak di-*retune* pada data uji.

### 1. Ablation Non-DL pada Validasi P05 (Seed = 1)
| Varian | Konfigurasi | Seed | ΔSI-SDR Total (dB) | SNR −5 dB | SNR 0 dB | SNR +5 dB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| N0 | Wiener default (`alpha=1.0`, `frame_awal`) | 1 | -2.684 | -1.977 | -3.255 | -2.820 |
| **N1a (W0, Beku)** | **Parametric Wiener (`alpha=0.25`, `energi_rendah`)** | **1** | **-0.347** | **-0.016** | **-0.338** | **-0.686** |
| N1b | Parametric Wiener (`alpha=0.50`, `energi_rendah`) | 1 | -0.495 | -0.109 | -0.475 | -0.901 |
| N1c | Parametric Wiener (`alpha=1.00`, `energi_rendah`) | 1 | -0.730 | -0.291 | -0.676 | -1.222 |
| N1d | Parametric Wiener (`alpha=1.50`, `energi_rendah`) | 1 | -0.917 | -0.456 | -0.831 | -1.465 |
| N1e | Parametric Wiener (`alpha=2.00`, `energi_rendah`) | 1 | -1.077 | -0.606 | -0.960 | -1.664 |

**Kesimpulan:** Mengganti estimasi bising dari frame awal ke 15% frame berenergi terendah serta membekukan `alpha = 0.25` (N1a) meningkatkan ΔSI-SDR validasi sebesar **+2,34 dB** dibanding Wiener default (N0) tanpa melakukan *retune* pada data uji.

### 2. Evaluasi Konfigurasi Akhir 3 Seed (Batas Bawah Komparasi — `W0`)
| Model | ΔSI-SDR Total (3 Seed) | SNR −5 dB | SNR 0 dB | SNR +5 dB | Ukuran (KB) | Latensi 3 dtk (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wiener Baseline (Non-DL, α=0.25 beku)** | **-0.2854 ± 0.0609 dB** | **+0.1536 ± 0.1574 dB** | **-0.3151 ± 0.2379 dB** | **-0.6946 ± 0.0917 dB** | **0.16 KB** | **3.13 ± 0.83 ms** |

**Catatan batas metode:** Pada bising berat (−5 dB) Wiener sudah memberi peningkatan positif (`+0.15 dB`) dengan biaya komputasi sangat ringan (`0.16 KB`, `3.13 ms` per 3 detik audio), namun pada SNR tinggi (+5 dB) asumsi stasioneritas menyebabkan sedikit atenuasi sinyal ucapan (`-0.69 dB`). Angka ini menjadi batas bawah (*lower bound*) pembanding bagi seluruh jalur Deep Learning, dengan acuan batas atas fase campuran sebesar `12,4 dB` (oracle masker IRM pada campuran P05 terukur di `+8,14 dB`).