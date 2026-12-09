# Hasil Komparasi Tim 15 (Dibangkitkan Otomatis oleh `run_all.py`)

- **Status Verifikasi `data_hash`:** SERAGAM (`a565707907851999be537f7e1272a55d`)
- **Daftar Seed Evaluasi:** `[1, 2, 3]`

## 1. Rekapitulasi Konfigurasi Akhir (Rerata ± Simpangan Baku)

| NIM | Model | Jumlah Seed | val_acc (Rerata ± SB) | val_macro_f1 / ΔSI-SDR (Rerata ± SB) | Rerata Durasi (s) | Perangkat | data_hash |
|---|---|---:|---|---|---:|---|---|
| baseline | wiener_baseline | 3 | **0.0000 ± 0.0000 (perintah)** | **SI-SDR -0.2854 ± 0.0609 dB** | 2.3 | cpu laptop | `a56570790785...` |
| 122450021 | tl | 3 | **0.1083 ± 0.0289** | **0.1056 ± 0.0330** | 159.9 | cpu laptop | `a56570790785...` |
| 123450074 | cnn | 3 | **0.0917 ± 0.0520** | **0.0838 ± 0.0388** | 39.6 | cpu laptop | `a56570790785...` |
| 123450082 | ae | 3 | **0.0000 ± 0.0000 (perintah)** | **SI-SDR -0.2396 ± 0.0288 dB** | 122.8 | cpu laptop | `a56570790785...` |
| 123450088 | rnn | 3 | **0.1167 ± 0.0289** | **0.0994 ± 0.0137** | 11.7 | cpu laptop | `a56570790785...` |

## 2. Rincian Eksekusi Per Seed

| NIM | Model | seed | val_acc | val_macro_f1 / ΔSI-SDR | test_acc | durasi (s) | perangkat | data_hash |
|---|---|---:|---|---|---|---|---|---|
| baseline | wiener_baseline | 1 | 0.0000 (perintah) | SI-SDR -0.3467 dB | — | 2.3 | cpu laptop | `a56570790785...` |
| baseline | wiener_baseline | 2 | 0.0000 (perintah) | SI-SDR -0.2249 dB | — | 2.3 | cpu laptop | `a56570790785...` |
| baseline | wiener_baseline | 3 | 0.0000 (perintah) | SI-SDR -0.2845 dB | — | 2.3 | cpu laptop | `a56570790785...` |
| 122450021 | tl | 1 | 0.1250 | 0.1352 | — | 159.9 | cpu laptop | `a56570790785...` |
| 122450021 | tl | 2 | 0.0750 | 0.0700 | — | 159.9 | cpu laptop | `a56570790785...` |
| 122450021 | tl | 3 | 0.1250 | 0.1117 | — | 159.9 | cpu laptop | `a56570790785...` |
| 123450074 | cnn | 1 | 0.1500 | 0.1255 | — | 41.7 | cpu laptop | `a56570790785...` |
| 123450074 | cnn | 2 | 0.0500 | 0.0487 | — | 54.7 | cpu laptop | `a56570790785...` |
| 123450074 | cnn | 3 | 0.0750 | 0.0773 | — | 22.3 | cpu laptop | `a56570790785...` |
| 123450082 | ae | 1 | 0.0000 (perintah) | SI-SDR -0.2287 dB | — | 122.8 | cpu laptop | `a56570790785...` |
| 123450082 | ae | 2 | 0.0000 (perintah) | SI-SDR -0.2179 dB | — | 122.8 | cpu laptop | `a56570790785...` |
| 123450082 | ae | 3 | 0.0000 (perintah) | SI-SDR -0.2723 dB | — | 122.8 | cpu laptop | `a56570790785...` |
| 123450088 | rnn | 1 | 0.1500 | 0.1119 | — | 12.2 | cpu laptop | `a56570790785...` |
| 123450088 | rnn | 2 | 0.1000 | 0.0847 | — | 11.9 | cpu laptop | `a56570790785...` |
| 123450088 | rnn | 3 | 0.1000 | 0.1015 | — | 11.1 | cpu laptop | `a56570790785...` |
