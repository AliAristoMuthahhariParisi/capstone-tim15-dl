# Catatan Eksperimen Transfer Learning (MobileNetV2) — NIM 122450021

## 1. Desain Arsitektur & Keputusan Utama (Modul 03, 04, 06)
- **Backbone Pralatih:** MobileNetV2 (bobot ImageNet) yang diadaptasi dari masukan RGB 3 kanal menjadi spektrogram magnitudo 1 kanal melalui replikasi 3 kanal dan interpolasi bilinear ke resolusi `128 x 128`.
- **Kepala Penaksir Masker Spektrogram:** Modul konvolusi 2D ringan (`Conv2d(3,16) -> ReLU -> Conv2d(16,3) -> Sigmoid`) yang memodulasi spektrogram masukan sebelum masuk ke backbone, selaras dengan pendekatan penaksiran masker pada kasus *speech enhancement* tim.
- **Strategi Pembekuan (*Partial Freezing*):** Lapisan konvolusi awal dibekukan (`requires_grad = False`), sementara 15 tensor parameter terakhir backbone, kepala masker, dan kepala klasifikasi linear diadaptasi.
- **Optimizer & Regularisasi:** `AdamW` (`weight_decay=1e-4`) dipilih untuk menstabilkan pembaruan bobot pada fitur pralatih yang sensitif terhadap skala gradien, dipadukan dengan `Dropout(p=0.2)` untuk menekan *overfitting* pada 160 sampel latih sesi meja.

## 2. Pencarian Hyperparameter (Seed 1, 8 Epoch)
Seluruh run menggunakan data primer sesi meja (`data_hash: a565707907851999be537f7e1272a55d`) dengan pembagian ketat antar-penutur (*speaker-independent*).

| Tag Eksperimen | Learning Rate | Dropout | Freeze Mode | Masker | val_acc | val_macro_f1 | Durasi (s) |
|---|---:|---:|---|---|---:|---:|---:|
| `tune_lr1e3_d02` (Terbaik) | `1e-3` | `0.2` | `partial` | Aktif | **0.1250** | **0.1352** | ~38.0 |
| `tune_lr5e4_d03` | `5e-4` | `0.3` | `partial` | Aktif | 0.0750 | 0.0422 | ~38.5 |
| `tune_lr1e4_d05` | `1e-4` | `0.5` | `partial` | Aktif | 0.1250 | 0.1140 | ~38.2 |

## 3. Studi Ablasi (3 Variasi pada Seed 1)
| Tag Ablasi | Perubahan Konfigurasi | val_acc | val_macro_f1 | Analisis Singkat |
|---|---|---:|---:|---|
| Konfigurasi Utama (`partial` + masker) | Baseline Sprint 2 (`lr=1e-3, d=0.2`) | **0.1250** | **0.1352** | Adaptasi blok akhir + masker memberi F1 tertinggi |
| `abl_full_freeze` | Membekukan 100% backbone (`freeze_mode=full`) | 0.1250 | 0.1140 | Fitur visual ImageNet mentah kurang optimal membedakan fonem tanpa adaptasi blok akhir |
| `abl_unfreeze_all` | Membuka 100% backbone (`freeze_mode=none`) | 0.1000 | 0.0891 | Kapasitas penuh MobileNetV2 mengalami *overfitting* cepat pada 160 sampel latih |
| `abl_tanpa_masker` | Menghapus kepala masker spektrogram | 0.1000 | 0.0891 | Kehilangan modul penekanan bising latar menurunkan akurasi validasi |

## 4. Evaluasi Konfigurasi Akhir pada 3 Seed
| Seed | val_acc | val_macro_f1 | Status Batas Waktu (<= 20 menit) |
|---|---:|---:|---|
| Seed 1 (`final_seed1`) | 0.1250 | 0.1352 | Terpenuhi (< 1 menit di CPU laptop) |
| Seed 2 (`final_seed2`) | 0.0750 | 0.0700 | Terpenuhi (< 1 menit di CPU laptop) |
| Seed 3 (`final_seed3`) | 0.1250 | 0.1117 | Terpenuhi (< 1 menit di CPU laptop) |
| **Rerata ± Simpangan Baku** | **0.1083 ± 0.0289** | **0.1056 ± 0.0330** | **Valid (`data_hash: a565707907851999be537f7e1272a55d`)** |

## 5. Efisiensi Komputasi & Keterbatasan
- **Efisiensi Model:** Total parameter ~2,24 juta (parameter terlatih ~1,04 juta pada mode *partial*), ukuran ekspor ONNX ±8,7 MB, dan latensi inferensi CPU laptop ±18–25 ms per sampel.
- **Keterbatasan:** Akurasi lintas-penutur (4 penutur latih, 1 penutur validasi) berada di sekitar peluang acak 10 kelas (`0.10`) karena karakteristik vokal antar-penutur berbeda tajam dan ukuran sampel latih meja terbatas (160 rekaman).
