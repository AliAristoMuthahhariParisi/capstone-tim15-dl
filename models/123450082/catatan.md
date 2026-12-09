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

---

## Sprint 2 — Task #22: Penyempurnaan Jalur Autoencoder (AE), Ablation, 3 Seed, & ONNX

- **Protokol evaluasi:** Menggunakan data Sprint 1 apa adanya tanpa pengambilan data ulang (`P01–P04` latih: 40 klip ucapan bersih + 108,0 detik pool bising mesin; `P05` validasi: 40 baris / 10 klip bersih + 27,0 detik pool bising). `--final` (`P06` uji) **tidak dijalankan**.
- **Kunci validasi (`data_hash`):** `a565707907851999be537f7e1272a55d` (cocok dengan `data/MANIFEST.json` + `split:2026`).
- **Penyempurnaan komponen dari Sprint 1:**
  1. Mengubah AE 1-lapis rekonstruksi (`X → X`) dengan *loss* MSE menjadi **Small U-Net 2-level** (7.979 parameter) dengan *skip connections* dan keluaran *Ratio Mask* (`Sigmoid`) tanpa `BatchNorm2d` agar tahan pergeseran penutur (`P01–P04` ke `P05`).
  2. Memasukkan fitur 2-kanal (log-magnitudo terstandarisasi + kontras di atas lantai bising persentil 15% per frekuensi) dan melatih langsung memakai **loss −SI-SDR** (via `torch.istft` dengan fase campuran) + `0.5 × L1` log-magnitudo selama 15 *epoch* (AdamW, `lr=5e-3`, *CosineAnnealingLR*).
  3. Hasil ΔSI-SDR validasi meningkat **+0,52 dB** dibanding Sprint 1 (`-0,76 dB` → **`-0,2396 ± 0,0288 dB`**).

### 1. Ablation Utama #1 (1 Seed): Sebelum vs Sesudah Koreksi Label Kalimat (+2)
Evaluasi dilakukan menggunakan pencocokan templat ucapan (*1-NN cosine matching* pada ciri spektral teredam rata-rata bising) pada data validasi `P05`, tanpa memilih geser dari SI-SDR model akhir.

| Varian | Konfigurasi Label Kalimat | Jumlah Pasangan (`n`) | Akurasi Pencocokan Ucapan | Rata-rata Kosinus Pasangan Sama |
| :--- | :--- | :---: | :---: | :---: |
| A0 | Tanpa geser kalimat (`shift = 0`) | 30 | 0.0% | -0.0208 |
| **A1** | **Koreksi geser kalimat +2 (`shift = +2`)** | **17** | **11.8%** | **-0.0029** |

**Kesimpulan:** Koreksi geser kalimat +2 (A1) memperbaiki kecocokan pasangan ucapan dari 0,0% (A0) menjadi 11,8% sekaligus menaikkan kesamaan kosinus, walaupun rendahnya skor mutlak menunjukkan variasi artikulasi dan derau latar pada 40 baris `P05` masih membatasi pencocokan templat sederhana.

### 2. Ablation Utama #2 (3 Seed + Efisiensi): Wiener (`W0`) vs AE Final (`W1` + ONNX)
Kedua metode dievaluasi pada campuran validasi `P05` dengan *random seed* identik (`1, 2, 3`) dan dibandingkan terhadap batas atas teoretis masker + fase campuran (**12,4 dB**).

| Varian | Model & Artefak | ΔSI-SDR Val (3 Seed) | Jarak ke Batas Atas 12,4 dB | Ukuran (KB) | Latensi 3 dtk CPU (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| W0 (Non-DL) | Parametric Wiener (`alpha=0.25` beku) | -0.2854 ± 0.0609 dB | 12.69 dB | 0.16 KB | 3.13 ± 0.83 ms (E2E) |
| **W1 (AE Final)** | **Small U-Net 2-Ch (`ae_final.onnx`, 7.979 param)** | **-0.2396 ± 0.0288 dB** | **12.64 dB** | **34.19 KB** | **3.57 ± 0.71 ms (ONNX) / 10.75 ± 1.55 ms (E2E)** |

**Kesimpulan:** Jalur AE (`W1`) hanya unggul tipis **+0,046 dB** atas Wiener (`W0`) dengan stabilitas antar-seed lebih baik (`sb 0,029` vs `0,061`) dan belum mencapai kenaikan +1 dB, sehingga tambahan ukuran `34,19 KB` dan latensi E2E `10,75 ms` (3,4× Wiener) belum sepadan secara kualitas pada anggaran data Sprint 1 meskipun keduanya tetap sangat ringan untuk operasi *real-time*.

### 3. Rincian Performa Terpisah per SNR (`S1` — Wajib di Tabel Final)
| Model | Seed 1 / 2 / 3 (Total) | SNR −5 dB (ΔSI-SDR) | SNR 0 dB (ΔSI-SDR) | SNR +5 dB (ΔSI-SDR) | Rata-rata Total (`S0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| W0 — Wiener (`alpha=0.25` beku) | `-0.347 / -0.225 / -0.285` | `+0.1536 ± 0.1574 dB` | `-0.3151 ± 0.2379 dB` | `-0.6946 ± 0.0917 dB` | `-0.2854 ± 0.0609 dB` |
| **W1 — AE Final (3 seed, ONNX)** | `-0.229 / -0.218 / -0.272` | **`+0.0948 ± 0.2609 dB`** | **`-0.4286 ± 0.2446 dB`** | **`-0.3851 ± 0.1356 dB`** | **`-0.2396 ± 0.0288 dB`** |

**Kesimpulan:** Pemecahan per SNR memperlihatkan keduanya mulai memberi kenaikan positif pada bising berat (−5 dB), sedangkan keunggulan utama AE dibanding Wiener tampak pada SNR +5 dB (`-0,39 dB` vs `-0,69 dB`, lebih baik +0,31 dB) karena masker adaptif AE lebih sedikit memangkas sinyal ucapan saat derau relatif rendah.

### 4. Keterbatasan Data & Metode (Masker + Fase Campuran)
- **Batas atas fase campuran (12,4 dB):** Karena AE memprediksi *Ratio Mask* magnitudo dan memakai kembali fase campuran saat `iSTFT`, rekonstruksi tidak pernah dapat melampaui batas atas teoretis `12,4 dB` (oracle Ideal Ratio Mask pada campuran `P05` terukur di `+8,14 dB`); jarak AE saat ini masih `12,64 dB` di bawah batas `12,4 dB`.
- **Kecukupan data Sprint 1:** Dataset latih hanya memuat **40 klip ucapan bersih** dari 4 penutur (`P01–P04`) dengan total durasi ucapan efektif < 2 menit. Volume dan keragaman penutur yang sangat terbatas ini membatasi kapasitas generalisasi jaringan *deep learning* ke penutur baru (`P05`), sehingga selisih AE atas pembanding non-DL Wiener tetap tipis (`+0,046 dB`).
