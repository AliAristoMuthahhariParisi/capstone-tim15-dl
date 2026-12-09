# Laporan Eksperimen Sprint 2 — Jalur CNN (123450074)

Semua angka di bawah berasal langsung dari keluaran `python models/123450074/run.py` dan dievaluasi melalui `src.common.evaluate` pada data primer `sesi-20261117-071715` (split penutur `P01–P04` latih / `P05` validasi, `data_hash: a565707907851999be537f7e1272a55d`, `n_test = 0`).

## 1. Pencarian Hyperparameter (Seed 1, `base_ch=32`, `masker=tanh`)

| Konfigurasi | `val_acc` | `val_macro_f1` | Durasi (s) | Berkas |
|---|---:|---:|---:|---|
| `lr=1e-3, epochs=15, dropout=0.2` | 0.0750 | 0.0850 | 26.8 | `results/123450074/eksperimen/metrics_tune_lr1e3_ep15_d02.json` |
| `lr=1e-3, epochs=15, dropout=0.3` | 0.1500 | 0.1218 | 27.8 | `results/123450074/eksperimen/metrics_tune_lr1e3_ep15_d03.json` |
| `lr=1e-3, epochs=15, dropout=0.5` | 0.0750 | 0.0782 | 21.0 | `results/123450074/eksperimen/metrics_tune_lr1e3_ep15_d05.json` |
| `lr=1e-3, epochs=20, dropout=0.3` | 0.1000 | 0.0890 | 23.8 | `results/123450074/eksperimen/metrics_tune_lr1e3_ep20_d03.json` |
| `lr=1e-3, epochs=30, dropout=0.3` | 0.1250 | 0.0961 | 31.6 | `results/123450074/eksperimen/metrics_tune_lr1e3_ep30_d03.json` |
| `lr=5e-4, epochs=15, dropout=0.2` | 0.0500 | 0.0400 | 22.0 | `results/123450074/eksperimen/metrics_tune_lr5e4_ep15_d02.json` |
| `lr=5e-4, epochs=15, dropout=0.3` | 0.1250 | 0.0986 | 21.0 | `results/123450074/eksperimen/metrics_tune_lr5e4_ep15_d03.json` |
| **`lr=5e-4, epochs=15, dropout=0.5`** | **0.1500** | **0.1255** | **21.2** | `results/123450074/eksperimen/metrics_tune_lr5e4_ep15_d05.json` |
| `lr=5e-4, epochs=20, dropout=0.5` | 0.1000 | 0.1089 | 24.1 | `results/123450074/eksperimen/metrics_tune_lr5e4_ep20_d05.json` |

## 2. Ablation Study (Seed 1, relatif terhadap `lr=5e-4, epochs=15, dropout=0.5`)

| Variasi | `val_acc` | `val_macro_f1` | Ukuran (`state_dict`) | Latensi 3 dtk | Berkas |
|---|---:|---:|---:|---:|---|
| Model lengkap (`base_ch=32`, masker `tanh`) | 0.1500 | 0.1255 | 133.13 KB | 6.73–9.06 ms | `results/123450074/eksperimen/metrics_abl_base.json` |
| Tanpa penaksir masker (`--tanpa-masker`) | 0.1000 | 0.1075 | 128.78 KB | 4.53 ms | `results/123450074/eksperimen/metrics_abl_tanpa_masker.json` |
| Masker `Sigmoid` multiplikatif | 0.1000 | 0.0715 | 133.13 KB | ~6.7 ms | `results/123450074/eksperimen/metrics_abl_masker_sigmoid.json` |
| Kapasitas kecil (`base_ch=16`) | 0.0750 | 0.0629 | 44.75 KB | 2.31 ms | `results/123450074/eksperimen/metrics_abl_ch16.json` |
| Kapasitas besar (`base_ch=64`) | 0.0500 | 0.0468 | 472.19 KB | 10.19 ms | `results/123450074/eksperimen/metrics_abl_ch64.json` |
| Pergeseran label latih `+2` (`--geser-label 2`) | 0.1500 | 0.1119 | 133.13 KB | — | `results/123450074/eksperimen/metrics_abl_geser2.json` |

Pembanding non-DL (Wiener STFT NumPy): 0 KB parameter latih, latensi 6.96 ms per 3 detik audio, `val_acc = 0.0000` (SI-SDR `-32.31 dB`).

## 3. Konfigurasi Akhir — Tiga Seed (`lr=5e-4, epochs=15, dropout=0.5`)

| Seed | `val_acc` | `val_macro_f1` | Durasi (s) | Berkas |
|---|---:|---:|---:|---|
| 1 | 0.1500 | 0.1255 | 41.7 | `results/123450074/metrics.json` |
| 2 | 0.0500 | 0.0487 | 54.7 | `results/123450074/eksperimen/metrics_final_seed2.json` |
| 3 | 0.0750 | 0.0773 | 22.3 | `results/123450074/eksperimen/metrics_final_seed3.json` |
| **Rerata ± simpangan baku** | **0.0917 ± 0.0425** | **0.0838 ± 0.0317** | **39.6 ± 13.3** | — |
