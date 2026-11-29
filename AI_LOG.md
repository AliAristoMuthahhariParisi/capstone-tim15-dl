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
