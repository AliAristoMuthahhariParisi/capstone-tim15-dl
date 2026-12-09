# AI_LOG — Tim 15

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-10-31 | 123450088 | DeepSeek | Menyiapkan repo tim: perintah clone, cabang `123450088/kerja`, commit/push, dan format pengikatan repo di Workbench | Perintah dijalankan sendiri; folder tujuan clone diubah dan nama cabang disesuaikan dengan kebiasaan tim; isi Log Sprint 0 ditulis ulang sesuai keadaan sebenarnya |
| 2026-11-03 | 123450088 | DeepSeek | Menyusun draf `rencana/t15-ucapan-bersih.yaml` (240 kondisi) dan memeriksa ulang `PROTOKOL.md` tim | Jumlah kondisi dan durasi dihitung sendiri dari kartu kasus; temuan protokol (metrik SI-SDR, opsi `--pred-test`, ukuran ONNX) dipakai untuk revisi |
| 2026-11-12 | 123450088 | DeepSeek | kerangka `run.py` jalur RNN (LSTM + kepala masker) untuk kartu #13 | menyesuaikan bentuk masukan ke spektrogram 32×40 dari `data.py` tim, menambah assert bentuk keluaran, dan memastikan split memakai `data.muat()` bukan split buatan sendiri |
| 2026-11-12 | 123450088 | DeepSeek | menyusun jadwal 240 kondisi dan skrip gladi untuk kartu #9 | memperbaiki durasi jadi 4 detik + 0,5 detik jeda, dan menyesuaikan urutan blok dengan `rencana.yaml` tim |
| 2026-11-12 | 123450088 | DeepSeek | Memperbarui `models/123450088/catatan.md` dan metrik setelah run 30 epoch | Angka diambil dari log run sendiri; alasan optimizer dan pilihan regularisasi ditulis ulang dengan kalimat sendiri |
| 2026-11-23 | 123450088 | DeepSeek | melatih RNN pada data primer dan menyusun `catatan.md` | mengubah default epoch 30 menjadi 60 setelah melihat val_acc berhenti naik; tabel 3 seed saya isi sendiri dari hasil run, bukan dari keluarannya |
| 2026-11-23 | 123450088 | DeepSeek | mendiagnosis kenapa val_acc semua jalur hanya sekitar 0,10 | saya ukur sendiri energi audio per kondisi alat dan sebaran fitur per kelas; kesimpulannya bising mesin tidak terdeteksi di rekaman, jadi angka rendah bukan karena arsitektur |
| 2026-11-10 | 123450082 | Gemini | Membuat kerangka dasar Small U-Net Autoencoder untuk Task #15 | Menyesuaikan ukuran channel dan dimensi layer agar pas dengan matriks 32x40 dari data primer |
| 2026-11-17 | 123450082 | Gemini | Membuat baseline Wiener Filter dengan modul noisereduce untuk Task #8 | Menambahkan fungsi pemotong 1 detik awal pada audio sesuai `PROTOKOL.md` tim |
| 2026-11-29 | 123450082 | Gemini | Memperbaiki error ModuleNotFoundError di `run.py` dan `baseline_model.py` | Menyesuaikan path `AKAR` dari parent[1] menjadi parent[2] sesuai kedalaman folder `models/123450082` |
| 2026-11-29 | 123450082 | Gemini | Menyusun argumen analisis hasil SI-SDR negatif dan akurasi 0 untuk `catatan.md` | Argumen disesuaikan dengan konteks Sprint 1 tim bahwa data meja sudah bersih sehingga model kesulitan mencari bising |
| 2026-11-29 | 123450082 | Gemini | Mencari baris yang tepat untuk mencetak bukti dimensi tensor di `run.py` | Menyisipkan `print(shape)` pada inisialisasi awal dan iterasi epoch pertama agar log tidak penuh |
| 2026-12-08 | 123450088 | DeepSeek | Menyiapkan eksperimen Sprint 2 jalur RNN: menambah argumen CLI untuk tuning dan ablation di `run.py` | Membuat `bangun_rnn()` menerima hidden/layers/bidir/masker/dropout/sel, lalu menambah `--tag` supaya hasil eksperimen tidak menimpa `metrics.json` resmi |
| 2026-12-08 | 123450088 | DeepSeek | Menyusun tabel pencarian hyperparameter dan ablation di `models/123450088/catatan.md` | Seluruh angka saya ambil dari run sendiri; analisis ditulis sendiri, termasuk peringatan bahwa selisih 1-2 jawaban belum bisa disimpulkan |
| 2026-12-08 | 123450088 | DeepSeek | Menjalankan tiga seed konfigurasi akhir dan menyusun rekapnya | Konfigurasi akhir dipilih dari hasil tuning (hidden 64, dropout 0.2); rerata dan simpangan baku saya hitung dari tiga berkas metrics yang saya simpan sendiri |
| 2026-12-09 | 123450074 | Gemini | Memperbarui `models/123450074/run.py` untuk eksperimen Sprint 2 (argumen CLI tuning, ablation masker/kanal/geser label, benchmark ukuran KB/ms, dan penyimpanan subfolder `eksperimen/`) | Menyelaraskan parameter default ke konfigurasi optimal (`lr=5e-4`, `epochs=15`, `dropout=0.5`), menjaga `metrics.json` resmi agar tidak tertimpa, dan menambahkan pengukuran latensi Wiener filter NumPy |
| 2026-12-09 | 123450074 | Gemini | Menyusun hasil tuning, >= 2 ablation, 3 seed konfigurasi akhir, serta analisis bukti keterbatasan data pada `models/123450074/catatan.md` dan `docs/laporan-sprint2-123450074.md` | Seluruh angka akurasi, Macro-F1, RMS audio mentah per kondisi aktuator, serta latensi/ukuran KB diambil dari eksekusi nyata di repo dan ditafsirkan secara jujur terhadap peluang acak |
