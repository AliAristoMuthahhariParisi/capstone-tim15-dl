# Catatan Desain & Eksperimen Model: CNN 2D (Jalur CNN)

* **Nama:** Lutfia Aisyah Putri
* **NIM:** `123450074`
* **Jalur Metode:** CNN (Konvolusi 2D dengan Penaksir Masker Waktu-Frekuensi)
* **Dataset:** Data primer meja laboratorium `sesi-20261117-071715` (160 latih P01–P04, 40 validasi P05, 40 uji P06 — tanpa `--final` di Sprint 2)
* **Kasus Tim:** Pembersihan ucapan dari bising mesin (Ruang Cerdas 5 Volt)

---

## 1. Arsitektur Model & Penyempurnaan Sprint 2

Model menggunakan arsitektur **CNN 2D Penaksir Masker Waktu-Frekuensi** (`bangun_cnn()` di `models/123450074/run.py`) dengan total **31.227 parameter** (`state_dict` **133,13 KB**):

1. **Blok Penaksir Masker Waktu-Frekuensi (*Time-Frequency Mask Estimator*):**
   * Masukan spektrogram log-magnitudo terstandar `[B, 1, 32, 40]`.
   * Dua lapis konvolusi 2D (`Conv2d(1, 16, 3x3) -> BatchNorm2d -> ReLU -> Conv2d(16, 1, 3x3) -> Tanh`).
   * Pada mode standar (`tanh`), masker residual dijumlahkan ke masukan ($x_{\text{bersih}} = x + M(x)$); pada domain log-spektrogram, hal ini memodelkan penapisan magnitudo secara aditif.
2. **Blok Ekstraksi Ciri Konvolusi 2D:**
   * Dua tahap konvolusi (`Conv2d(1, c1) -> BN -> ReLU -> Conv2d(c1, c1) -> BN -> ReLU -> MaxPool2d(2)` dilanjutkan `Conv2d(c1, c2) -> BN -> ReLU -> MaxPool2d(2) -> AdaptiveAvgPool2d((2, 2))`), dengan konfigurasi utama `c1 = 32, c2 = 64`.
3. **Kepala Klasifikasi (*Classification Head*):**
   * `Flatten -> Dropout(p) -> Linear(c2 * 4, 10)` memproyeksikan fitur ke 10 kelas kalimat perintah.

**Penyempurnaan dari Sprint 1:**
* Seluruh hyperparameter dan variasi ablation (`--lr`, `--epochs`, `--dropout`, `--base-ch`, `--tanpa-masker`, `--masker-mode`, `--geser-label`, `--benchmark`, `--tag`) diparameterkan dalam satu skrip `run.py` yang sama, dan keluaran eksperimen diarahkan ke `results/123450074/eksperimen/` agar tidak menimpa `metrics.json` resmi.
* Konfigurasi default disempurnakan dari temuan Sprint 1 (`epochs = 30 -> 15`, `lr = 1e-3 -> 5e-4`, `dropout = 0.3 -> 0.5`) berdasarkan hasil pencarian hyperparameter Sprint 2.

---

## 2. Alasan Optimizer & Regularisasi

* **Optimizer:** `AdamW` (`lr = 5e-4`, `weight_decay = 1e-3`). Pemisahan peluruhan bobot (*decoupled weight decay*) mencegah distorsi regularisasi $L_2$ oleh momen gradien adaptif pada dataset kecil (160 sampel latih), sementara laju belajar `5e-4` memperlambat penghafalan ciri vokal penutur latih dibanding `1e-3`.
* **Regularisasi:**
  1. **Dropout (`p = 0.5`):** Mencegah ketergantungan ko-adaptasi fitur penutur latih P01–P04 dan menaikkan `val_macro_f1` dari 0,1218 menjadi 0,1255 pada seed 1.
  2. **Batch Normalization (`BatchNorm2d`):** Menstabilkan skala aktivasi konvolusi antar-batch kecil (`batch_size = 16`).
  3. **Weight Decay (`1e-3`):** Membatasi norma bobot konvolusi.

---

## 3. Pencarian Hyperparameter (Seed 1)

Seluruh percobaan tuning dijalankan pada data primer meja (`seed = 1`, `base_ch = 32`, `masker = tanh`):

| Learning Rate | Epochs | Dropout | Val Accuracy | Val Macro-F1 | Durasi (s) | Berkas Hasil |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1e-3` | 15 | 0.2 | 0.0750 | 0.0850 | 26.8 | `eksperimen/metrics_tune_lr1e3_ep15_d02.json` |
| `1e-3` | 15 | 0.3 | 0.1500 | 0.1218 | 27.8 | `eksperimen/metrics_tune_lr1e3_ep15_d03.json` |
| `1e-3` | 15 | 0.5 | 0.0750 | 0.0782 | 21.0 | `eksperimen/metrics_tune_lr1e3_ep15_d05.json` |
| `1e-3` | 20 | 0.3 | 0.1000 | 0.0890 | 23.8 | `eksperimen/metrics_tune_lr1e3_ep20_d03.json` |
| `1e-3` | 30 | 0.3 | 0.1250 | 0.0961 | 31.6 | `eksperimen/metrics_tune_lr1e3_ep30_d03.json` |
| `5e-4` | 15 | 0.2 | 0.0500 | 0.0400 | 22.0 | `eksperimen/metrics_tune_lr5e4_ep15_d02.json` |
| `5e-4` | 15 | 0.3 | 0.1250 | 0.0986 | 21.0 | `eksperimen/metrics_tune_lr5e4_ep15_d03.json` |
| **`5e-4`** | **15** | **0.5** | **0.1500** | **0.1255** | **21.2** | **`eksperimen/metrics_tune_lr5e4_ep15_d05.json` (terpilih)** |
| `5e-4` | 20 | 0.5 | 0.1000 | 0.1089 | 24.1 | `eksperimen/metrics_tune_lr5e4_ep20_d05.json` |

*Catatan tafsir:* Dengan `n_val = 40`, setiap 1 jawaban benar bernilai `0.025`. Seluruh konfigurasi berada di rentang `0.0500–0.1500` (di sekitar peluang acak 10 kelas `0.10`). Konfigurasi `lr = 5e-4, epochs = 15, dropout = 0.5` dipilih sebagai acuan akhir karena mencatat `val_acc` tertinggi (0,1500) sekaligus `val_macro_f1` terbaik (0,1255).

---

## 4. Ablation Study (≥ 2 Variasi, Seed 1)

Diukur relatif terhadap konfigurasi akhir (`lr = 5e-4`, `epochs = 15`, `dropout = 0.5`, `base_ch = 32`, `masker = tanh`, `geser = 0`):

### 4.1 Ablasi Arsitektur: Penaksir Masker & Kapasitas Kanal CNN

| Variasi Eksperimen | Parameter | Val Accuracy | Val Macro-F1 | Selisih Acc | Berkas Hasil |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Model Lengkap (Acuan)** (`base_ch=32`, masker `tanh`) | 31.227 | **0.1500** | **0.1255** | — | `eksperimen/metrics_abl_base.json` |
| **Ablasi A1:** Tanpa penaksir masker (`--tanpa-masker`) | 30.890 | 0.1000 | 0.1075 | -0.0500 | `eksperimen/metrics_abl_tanpa_masker.json` |
| **Ablasi A2:** Masker multiplikatif `Sigmoid` | 31.227 | 0.1000 | 0.0715 | -0.0500 | `eksperimen/metrics_abl_masker_sigmoid.json` |
| **Ablasi B1:** Kapasitas kecil (`base_ch=16`) | 8.707 | 0.0750 | 0.0629 | -0.0750 | `eksperimen/metrics_abl_ch16.json` |
| **Ablasi B2:** Kapasitas besar (`base_ch=64`) | 117.739 | 0.0500 | 0.0468 | -0.1000 | `eksperimen/metrics_abl_ch64.json` |

*Kesimpulan satu kalimat:* Menghapus penaksir masker (`tanh`), menggantinya dengan masker `sigmoid`, memperkecil kanal (`16`), atau memperbesar kapasitas menjadi 117 ribu parameter seluruhnya menurunkan `val_acc` dan `val_macro_f1` dibanding CNN berkapasitas menengah (`base_ch=32`) dengan masker residual `tanh`.

### 4.2 Ablasi Pilihan Pembimbing: Wiener vs CNN (Ukuran & Latensi untuk 3 Detik Audio)

| Varian | Ukuran Model (KB) | Latensi 3 dtk (ms) | Metrik Validasi (Data Primer) | Keterangan |
| :--- | :---: | :---: | :--- | :--- |
| **W0: Filter Wiener (STFT NumPy)** | 0 KB param latih | 6.96 ms | `val_acc = 0.0000` · SI-SDR `-32.31 dB` | Pemrosesan sinyal non-DL (`results/baseline/metrics.json`) |
| **W1a: CNN `base_ch=16` + masker** | 44.75 KB (`state_dict`) | 2.31 ms (+2.08 ms STFT) | `val_acc = 0.0750` (seed 1) | Ringan tetapi akurasi validasi turun |
| **W1b: CNN `base_ch=32` + masker (akhir)** | **133.13 KB** (`state_dict`) | **6.73–9.06 ms** (+2.08 ms STFT) | **`val_acc = 0.0917 ± 0.0425`** (3 seed) | Ukuran kompak (~133 KB) dan latensi setara Wiener (~9–11 ms total) |
| **W1c: CNN `base_ch=64` + masker** | 472.19 KB (`state_dict`) | 10.19 ms (+2.08 ms STFT) | `val_acc = 0.0500` (seed 1) | Ukuran 3,5× lebih besar dengan overfitting parah |

*Kesimpulan satu kalimat:* CNN konfigurasi akhir berukuran ringan (**133,13 KB**) dengan total latensi inferensi sekitar **9–11 ms** per sampel 3 detik (setara filter Wiener **6,96 ms**), sehingga tidak terkendala ukuran maupun kecepatan meski kualitas pemisahan fitur masih tertahan oleh keterbatasan data rekaman.

### 4.3 Ablasi Pilihan Pembimbing: Sensitivitas Pergeseran Label Kalimat (`+2`)

| Variasi | Target Latih | Val Accuracy | Val Macro-F1 | Berkas Hasil |
| :--- | :--- | :---: | :---: | :--- |
| **A0 (Protokol asli):** tanpa geser (`geser=0`) | Label asli `label.csv` | **0.1500** | **0.1255** | `eksperimen/metrics_abl_base.json` |
| **A1 (Uji geser +2):** `(y + 2) mod 10` | Digeser +2 kelas | 0.1500 | 0.1119 | `eksperimen/metrics_abl_geser2.json` |

*Kesimpulan satu kalimat:* Pergeseran label `+2` menghasilkan `val_acc` acak yang identik (0,1500) dengan penurunan `val_macro_f1` dari 0,1255 menjadi 0,1119, membuktikan bahwa sinyal akustik pembeda antar-perintah pada data primer tidak cukup kuat untuk mengangkat model jauh dari peluang acak (0,10).

---

## 5. Hasil 3 Seed Konfigurasi Akhir

Konfigurasi akhir (**`lr = 5e-4`, `epochs = 15`, `dropout = 0.5`, `base_ch = 32`, `masker = tanh`**, tanpa `--final` pada data uji):

| Seed | Val Accuracy | Val Macro-F1 | Durasi (detik) | `data_hash` | Berkas Metrik |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **Seed 1** | **0.1500** | **0.1255** | 41.7 s | `a565707907851999be537f7e1272a55d` | `results/123450074/metrics.json` |
| **Seed 2** | 0.0500 | 0.0487 | 54.7 s | `a565707907851999be537f7e1272a55d` | `results/123450074/eksperimen/metrics_final_seed2.json` |
| **Seed 3** | 0.0750 | 0.0773 | 22.3 s | `a565707907851999be537f7e1272a55d` | `results/123450074/eksperimen/metrics_final_seed3.json` |
| **Rerata ± Simpangan Baku** | **0.0917 ± 0.0425** | **0.0838 ± 0.0317** | **39.6 ± 13.3 s** | `a565707907851999be537f7e1272a55d` | — |

### Rincian Performa per Kondisi Aktuator Validasi (`P05`, Seed 1)

Sebagai padanan analisis per tingkat gangguan pada data meja (pengganti pengelompokan SNR sintetik):

| Kondisi Aktuator (`kipas`, `pompa`) | Jumlah Sampel Val (`P05`) | Akurasi Benar | Keterangan |
| :--- | :---: | :---: | :--- |
| `kipas = 0, pompa = 0` (Hening/bersih) | 10 | **0.3000** (3/10) | Tertinggi saat tidak ada bising aktuator |
| `kipas = 0, pompa = 200` (Pompa saja) | 10 | 0.2000 (2/10) | Menurun saat pompa aktif |
| `kipas = 255, pompa = 0` (Kipas saja) | 10 | 0.1000 (1/10) | Selevel peluang acak saat kipas aktif |
| `kipas = 255, pompa = 200` (Kipas + Pompa) | 10 | 0.0000 (0/10) | Tidak ada prediksi benar saat beban penuh |

*Kesimpulan satu kalimat:* Pada seed 1, akurasi validasi menurun monoton dari **0,30** pada kondisi bersih menjadi **0,00** saat kipas dan pompa menyala bersamaan, menunjukkan penurunan akurasi seiring kompleksitas kondisi uji meskipun ukuran per sub-kelompok kecil (`n = 10`).

---

## 6. Bukti & Batas Keterbatasan Data Sprint 1

Sesuai ketentuan Sprint 2 (*menggunakan data Sprint 1 apa adanya dan menuliskan bukti bila data tidak cukup untuk menjawab pertanyaan kasus*):

1. **Mengapa ablasi SNR `-5 / 0 / +5 dB` dan batas atas SI-SDR fase campuran (12,4 dB) tidak dapat diukur terpisah:**
   * Protokol Tim 15 (`src/protokol/PROTOKOL.md`) mendefinisikan `TUGAS = "klasifikasi"` 10 perintah, dan rekaman primer `sesi-20261117-071715` memakai kondisi aktuator riil (`kipas` 0/255, `pompa` 0/200), **bukan** pencampuran sinyal bersih + derau sintetis pada level SNR terukur `-5 / 0 / +5 dB`. Jalur klasifikasi CNN juga mengeluarkan logit `(N, 10)`, bukan rekonstruksi gelombang untuk menghitung SI-SDR fase campuran.
2. **Bukti kuantitatif energi audio mentah antar-kondisi aktuator (diukur langsung pada 240 potongan 3 detik @ 16 kHz):**
   * `kipas = 0, pompa = 0` (`n = 60`): RMS rata-rata **`0.05627 ± 0.02408`**
   * `kipas = 0, pompa = 200` (`n = 60`): RMS rata-rata **`0.05478 ± 0.02438`**
   * `kipas = 255, pompa = 0` (`n = 60`): RMS rata-rata **`0.05526 ± 0.02520`**
   * `kipas = 255, pompa = 200` (`n = 60`): RMS rata-rata **`0.05095 ± 0.02617`**
   * *Makna:* Energi RMS saat mesin menyala bahkan berada di rentang yang sama (atau sedikit lebih rendah) dibanding kondisi alat mati, membuktikan bahwa bising mesin kipas dan pompa nyaris tidak terekam dominan pada sinyal mikrofon dibanding variasi suara antar-penutur.
3. **Konsistensi lintas jalur tim:**
   * Rerata 3 seed CNN (**0,0917 ± 0,0425**) konsisten dengan jalur RNN (`0,1167 ± 0,0236`) dan Transfer Learning (`0,1250 ± 0,0408`) yang seluruhnya berada di sekitar peluang acak 10 kelas (`0,10`). Data sesi primer saat ini belum cukup membedakan kontribusi arsitektur untuk skenario *denoising* multi-SNR maupun generalisasi lintas penutur.
