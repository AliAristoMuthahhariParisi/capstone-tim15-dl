# Protokol evaluasi tim — Tim 15 (Ruang Cerdas 5 Volt)

Diisi Penjaga Data & Evaluasi (`123450074`), diajukan ke pembimbing lewat *pull request* ke `main`. Perubahan protokol pada Sprint 2 memperkuat koreksi Sprint 1 tanpa mengambil data ulang, menyediakan sakelar *sebelum vs sesudah koreksi*, dan diverifikasi dengan uji otomatis di `tests/test_protokol.py`.

## 1. Spesifikasi Protokol Aktif (Sprint 2)

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Pembersihan ucapan dari bising mesin |
| Sumber dataset | Data sesi meja resmi `sesi-20261117-071715` (`data/label.csv`, CSV sensor, dan `data/audio/*.wav`, 6 partisipan `P01`–`P06`, lihat `data/CATATAN-SESI.md`) serta fallback gladi simulasi |
| Jenis tugas (`TUGAS`) | `klasifikasi` |
| Target / label | 10 kelas kalimat perintah kendali alat meja uji (`0..9`) |
| Ukuran data latih / validasi / uji | `160 / 40 / 40` sampel (4 penutur latih, 1 penutur validasi, 1 penutur uji — total 240 kondisi) |
| Cara split | Pemisahan per penutur (*speaker-disjoint*): `P01`–`P04` latih (160), `P05` validasi (40), `P06` uji independen (40); dicek otomatis oleh `periksa_anti_bocor()` di `src/protokol/data.py` agar tidak ada penutur yang muncul di latih dan validasi/uji sekaligus |
| Metrik utama untuk komparasi | Peningkatan SI-SDR + akurasi perintah (serta macro-F1, ukuran model dalam KB, dan latensi inferensi dalam ms) |
| Praproses standar (mode `sesudah` koreksi) | `src/protokol/pemotong.py`: (1) potong 1,0 dtk pertama tiap kondisi 4,0 dtk (sisa 3,0 dtk / 48.000 sampel @ 16 kHz); (2) `filter_praproses()` menghilangkan offset DC dan menerapkan *high-pass filter* Butterworth orde-2 (`cutoff = 80 Hz`); (3) spektrogram log-magnitudo STFT (`N_FFT=512`, `32 frame × 40 bin`); (4) normalisasi z-score dihitung **dari data latih saja** |
| Sakelar ablation *sebelum vs sesudah* | Variabel lingkungan `TIM15_PROTOKOL=sebelum` (atau `data.muat(koreksi=False)`) mengembalikan mode sebelum koreksi (jendela 4,0 dtk utuh tanpa pemotongan transien dan tanpa tapis 80 Hz); `TIM15_GESER_LABEL=2` (atau `data.muat(geser_label=2)`) menguji sensitivitas pergeseran label latih `+2` |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop |
| Evaluasi data uji (`--final`) | **Belum disentuh di Sprint 2** (`n_test = 0` di seluruh `results/*/metrics.json`); hanya dijalankan sekali pada sprint terakhir |
| `data_hash` tim | Basis MANIFEST (7 berkas CSV `sesi-20261117-071715`): `288d1dad9a827a418a79826a69f54389`; hash evaluasi resmi (`split:2026`): **`a565707907851999be537f7e1272a55d`** (dipakai seragam oleh seluruh anggota: `122450021`, `123450074`, `123450082`, `123450088`) |

> **Catatan keselarasan audit:** Deskripsi kartu #24 mencantumkan referensi string hash `501193a51445ed432503a6d94841c27e` dan penyebutan uji `P01`. Pada repo riil sesi `sesi-20261117-071715` yang dipakai seragam oleh seluruh tim, hash evaluasi yang terhitung dari `data/MANIFEST.json` + `split:2026` adalah `a565707907851999be537f7e1272a55d`, dan partisipan uji yang diisolasi adalah **`P06`** (sementara `P01`–`P04` latih dan `P05` validasi; `P06` tetap tidak disentuh selama Sprint 2).

---

## 2. Perubahan Protokol dari Sprint 1 ke Sprint 2

| Komponen | Sprint 1 | Sprint 2 (Setelah Koreksi) | Lokasi Kode |
|---|---|---|---|
| **Tapis frekuensi (*filter*)** | Tanpa tapis frekuensi rendah / penghilangan DC eksplisit | Ditambahkan `filter_praproses()` (penghilangan DC + *high-pass* 80 Hz) untuk meredam dengung motor | `src/protokol/pemotong.py` |
| **Pemotong jendela** | `potong()` membuang 1,0 detik awal (sisa 3,0 detik) | Dipertahankan sebagai mode `sesudah`; ditambahkan `potong_sesuai_mode()` agar dapat dialihkan ke jendela utuh 4,0 detik | `src/protokol/pemotong.py` |
| **Sakelar *sebelum vs sesudah*** | Belum ada sakelar terpusat lintas jalur | Satu sakelar `TIM15_PROTOKOL=sebelum\|sesudah` dan argumen `muat(koreksi=..., geser_label=...)` dipakai bersama seluruh jalur | `src/protokol/data.py` |
| **Uji otomatis pemotong & pemisah** | Pengecekan manual lewat `__main__` | Suite uji otomatis (`unittest` / `pytest`) memverifikasi pemotong, filter, anti-bocor penutur, normalisasi latih-saja, dan `data_hash` | `tests/test_protokol.py` |
| **Contoh WAV inferensi** | Belum tersedia contoh WAV terpotong/tertapis | Fungsi `ekspor_contoh_wav()` mengekspor contoh WAV validasi `P05` (sebelum vs sesudah) ke `results/contoh_inferensi/` | `src/protokol/data.py` |
