# Laporan Eksperimen Sprint 2 — Jalur RNN (123450088)

Semua angka di bawah dibaca dari berkas `metrics_*.json` hasil `src.common.evaluate`. Hasil tuning/ablation ada di `results/123450088/eksperimen/` (bersama `pred_val_*.npy` pasangannya), sedangkan `metrics.json` adalah artefak resmi di `results/123450088/`.

Data: `sesi-20261117-071715`, split per penutur P01-P04 latih / P05 validasi / P06 uji, `data_hash a565707907851999be537f7e1272a55d`.


## 1. Pencarian hyperparameter (60 epoch, seed 1)

| Konfigurasi | val_acc | val_macro_f1 | durasi (s) | Berkas |
|---|---|---|---|---|
| hidden 32, dropout 0.2 | 0.0250 | 0.0083 | 13.7 | `results/123450088/eksperimen/metrics_tune_h32_d02.json` |
| hidden 32, dropout 0.3 | 0.0250 | 0.0091 | 12.8 | `results/123450088/eksperimen/metrics_tune_h32_d03.json` |
| hidden 32, dropout 0.5 | 0.0750 | 0.0545 | 13.1 | `results/123450088/eksperimen/metrics_tune_h32_d05.json` |
| hidden 64, dropout 0.2 | 0.1500 | 0.1119 | 13.8 | `results/123450088/eksperimen/metrics_tune_h64_d02.json` |
| hidden 64, dropout 0.3 | 0.1250 | 0.0873 | 13.8 | `results/123450088/eksperimen/metrics_tune_h64_d03.json` |
| hidden 64, dropout 0.5 | 0.1250 | 0.0836 | 13.8 | `results/123450088/eksperimen/metrics_tune_h64_d05.json` |
| hidden 128, dropout 0.2 | 0.0500 | 0.0450 | 16.7 | `results/123450088/eksperimen/metrics_tune_h128_d02.json` |
| hidden 128, dropout 0.3 | 0.0750 | 0.0852 | 16.6 | `results/123450088/eksperimen/metrics_tune_h128_d03.json` |
| hidden 128, dropout 0.5 | 0.0500 | 0.0432 | 17.1 | `results/123450088/eksperimen/metrics_tune_h128_d05.json` |

## 2. Ablation (relatif ke konfigurasi akhir, 60 epoch, seed 1)

| Variasi | val_acc | val_macro_f1 | durasi (s) | Berkas |
|---|---|---|---|---|
| Model lengkap (LSTM 64, masker, dropout 0.2) | 0.1500 | 0.1119 | 14.5 | `results/123450088/eksperimen/metrics_abl_base.json` |
| Ablasi A: tanpa kepala masker | 0.1500 | 0.1483 | 13.3 | `results/123450088/eksperimen/metrics_abl_tanpa_masker.json` |
| Ablasi B: LSTM menjadi GRU | 0.0750 | 0.0629 | 20.9 | `results/123450088/eksperimen/metrics_abl_gru.json` |
| Ablasi C: hidden 64 menjadi 32 | 0.0250 | 0.0083 | 13.6 | `results/123450088/eksperimen/metrics_abl_h32.json` |
| Ablasi D: hidden 64 menjadi 128 | 0.0500 | 0.0450 | 17.0 | `results/123450088/eksperimen/metrics_abl_h128.json` |
| Ablasi E: 1 lapis menjadi 2 lapis | 0.0250 | 0.0200 | 17.7 | `results/123450088/eksperimen/metrics_abl_2lapis.json` |

## 3. Konfigurasi akhir, tiga seed (hidden 64, dropout 0.2, 60 epoch)

| Seed | val_acc | val_macro_f1 | durasi (s) | Berkas |
|---|---|---|---|---|
| 1 | 0.1500 | 0.1119 | 12.2 | `results/123450088/metrics.json` |
| 2 | 0.1000 | 0.0847 | 14.8 | `results/123450088/eksperimen/metrics_final_seed2.json` |
| 3 | 0.1000 | 0.1015 | 13.9 | `results/123450088/eksperimen/metrics_final_seed3.json` |
| **Rerata ± simpangan baku** | **0.1167 ± 0.0236** | **0.0994 ± 0.0112** | — | — |

## 4. Catatan tafsir

- 40 contoh validasi: satu jawaban benar = 0.025. Selisih 0.1500 vs 0.1250 hanya 1 jawaban; 0.1500 vs 0.1000 hanya 2 jawaban.
- Semua konfigurasi berada di kisaran 0.025-0.150, yaitu sekitar peluang acak 10 kelas (0.10). Konfigurasi akhir dipilih sebagai yang terbaik pada data yang ada, bukan bukti model sudah belajar baik.
- Komponen paling berpengaruh di ablation adalah ukuran hidden, bukan kepala masker. Kepala masker bisa dilepas tanpa kerugian pada data ini.
- Penyebab utama angka rendah ada pada data: bising kipas/pompa nyaris tidak terekam (RMS 0.0555 saat semua alat mati vs 0.0568 saat kipas 255 + pompa 200 menyala).
