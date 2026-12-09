# Laporan tim — <Nama tim>

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Apa yang dibandingkan, pada kasus apa, dan satu kalimat temuan utama.

## Protokol
Apa yang membuat perbandingan antar-model adil: split beku (seed 2026), metrik, anggaran
komputasi, jumlah seed, cara data uji dievaluasi (sekali, oleh siapa, kapan).

## Hasil
Tabel komparasi lima model (+ baseline): val_acc dan val_macro_f1 rerata ± sb dari 3 seed,
jumlah parameter, durasi, test_acc (sekali). Satu analisis kesalahan per model (kelas yang
sering tertukar).

## Analisis
Mengapa hasilnya berbeda: penjelasan mekanistik yang diuji (bukan hanya "A lebih baik dari
B"); bedakan fakta eksperimen, interpretasi, dan dugaan.

## Rekomendasi
Model mana yang layak untuk anggaran komputasi ini, dengan alasan dari bukti dan batas
berlakunya.

### Inferensi: jalur terpilih dan biayanya

Jalur untuk inferensi: **Autoencoder (Small U-Net 2-kanal)**, `models/123450082/`.

- Alasan pemilihan: satu-satunya jalur yang keluarannya berupa sinyal bersih (sesuai
  tujuan purwarupa), paling ringan (7.979 parameter), dan artefak ONNX-nya terkecil.
- Artefak `models/123450082/ae_final.onnx`: **34,19 KB**.
- Latensi median per klip 3 detik di CPU (1 inti): **11-13 ms** untuk ONNX saja,
  **19-24 ms** end-to-end (STFT + model + iSTFT).
- DeltaSI-SDR rerata 3 seed: **-0,24 dB** (AE) vs -0,29 dB (Wiener).

Batas berlaku: DeltaSI-SDR masih negatif, jadi AE belum berhasil membersihkan sinyal pada
data sesi ini - ia cenderung sedikit menurunkan kualitas. Pada 5 contoh validasi, hanya
1 yang membaik. Penyebabnya bising kipas/pompa nyaris tidak terekam (lihat
`models/123450088/catatan.md` bagian 6). Pilihan AE di sini didasarkan pada ukuran,
latensi, dan kesesuaian tujuan purwarupa - bukan pada klaim peningkatan kualitas.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|

Komponen yang tidak tersedia (bila ada): siapa, mengapa, dan dampaknya pada komparasi.
