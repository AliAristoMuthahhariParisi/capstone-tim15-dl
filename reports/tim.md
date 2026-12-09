# Laporan tim — Tim 15

Kasus: **pembersihan ucapan dari bising mesin** (masker spektrum). Satu kasus, empat jalur
model. Dokumen ini merangkum Sprint 2; seluruh angka ditarik dari `results/*/metrics.json`
dan `reports/hasil_komparasi.md` (dibangkitkan `run_all.py --seeds 1 2 3`).

## Ringkasan

Dengan 3 seed pada data sesi yang sama (`data_hash a565707907851999be537f7e1272a55d`),
tidak ada jalur yang berhasil membersihkan sinyal: **ΔSI-SDR AE −0,2396 ± 0,0288 dB** dan
**Wiener −0,2854 ± 0,0609 dB**, keduanya masih di bawah campuran mentah
(SI-SDR masukan +0,01 dB). Untuk klasifikasi perintah, **RNN LSTM 0,1167 ± 0,0289** sedikit
di atas TL (0,1083), CNN (0,0917), tetapi semua berada di sekitar peluang acak 10 kelas
(0,10). **B-min dipilih AE** karena satu-satunya jalur yang keluarannya berupa sinyal
bersih, paling ringan (34,19 KB / 7.979 parameter), dengan latensi 3,57 ms per klip 3 detik.

## Protokol

- **Koreksi Sprint 2 (dipakai apa adanya, tanpa ambil data ulang):** geser label kalimat
  `+2`; pasangan bersih–bising **sintetis** pada SNR −5 / 0 / +5 dB; bising mesin diambil
  dari segmen sebelum ucapan (bising harian, terpisah waktu).
- **Split per penutur** (speaker-disjoint): P01–P04 latih (160), P05 validasi (40),
  P06 uji (40). **P06 tidak dievaluasi** di Sprint 2 (`n_test = 0` di seluruh
  `results/*/metrics.json`); evaluasi uji hanya sekali di sprint terakhir oleh Penjaga Data,
  dan kartu #28 memasukkan `--final` ke daftar "Hindari", sehingga data uji tetap utuh.
- **Metrik:** ΔSI-SDR per SNR + rata-rata (jalur pembersihan), akurasi perintah + macro-F1
  (jalur klasifikasi), dibandingkan terhadap **batas atas masker fase campuran 12,4 dB**.
- **Seed 1–3** pada konfigurasi akhir tiap jalur. Baseline starter (bukan Wiener tim)
  dilewati; yang dipakai sebagai pembanding non-DL adalah Wiener beku `alpha=0,25`.
- **Anggaran komputasi:** ≤ 20 menit per run di CPU laptop (semua jalur terpenuhi).

## Hasil

### 1. Perbandingan jalur (rerata ± simpangan baku, 3 seed)

Fakta dari `reports/hasil_komparasi.md` dan `results/*/metrics.json`.

| Jalur | NIM | ΔSI-SDR ± sb | Akurasi perintah ± sb | Ukuran | Latensi 3 dtk |
|---|---|---:|---:|---|---|
| Tanpa-bersih (campuran mentah) | — | **+0,013 ± 0,152 dB** | — | — | — |
| Wiener (baseline, non-DL) | — | −0,2854 ± 0,0609 dB | 0 (bukan pengklasifikasi) | 0,16 KB | 3,13 ± 0,83 ms |
| **AE (Small U-Net 2-ch)** | 123450082 | **−0,2396 ± 0,0288 dB** | 0 (bukan pengklasifikasi) | **34,19 KB** | 3,57 (ONNX) / 10,75 (E2E) ms |
| CNN 2D | 123450074 | tidak berlaku | 0,0917 ± 0,0520 | 133,13 KB (state_dict) | 6,73–9,06 ms |
| TL (MobileNetV2) | 122450021 | tidak berlaku | 0,1083 ± 0,0289 | tidak diukur | tidak diukur |
| RNN (LSTM) | 123450088 | tidak berlaku | **0,1167 ± 0,0289** | tidak diukur | tidak diukur |
| **Batas atas masker** | — | **12,4 dB** | — | — | — |

Catatan tabel: "tidak berlaku" = jalur klasifikasi tidak menghasilkan sinyal bersih sehingga
ΔSI-SDR tidak terdefinisi. "tidak diukur" = artefak ONNX belum dibuat untuk jalur tersebut.
Seluruh nilai akurasi berada di kisaran 0,05–0,15, yaitu di sekitar peluang acak 10 kelas.

### 2. SI-SDR masukan vs kenaikan, per SNR (wajib)

SI-SDR masukan = campuran mentah terhadap sinyal bersih (dihitung ulang, 3 seed;
`results/123450088/si_sdr_masukan.json`). ΔSI-SDR = kenaikan setelah pembersihan.

| Kondisi | SI-SDR masukan (absolut) | ΔSI-SDR Wiener | ΔSI-SDR AE |
|---|---:|---:|---:|
| SNR −5 dB | −5,23 | +0,1536 ± 0,1574 | +0,0948 ± 0,2609 |
| SNR 0 dB | −0,04 | −0,3151 ± 0,2379 | −0,4286 ± 0,2446 |
| SNR +5 dB | +5,30 | −0,6946 ± 0,0917 | −0,3851 ± 0,1356 |
| **Rata-rata** | **+0,01 ± 0,15** | **−0,2854 ± 0,0609** | **−0,2396 ± 0,0288** |

Fakta: tidak ada kondisi di mana kenaikan positif secara konsisten; hanya SNR −5 dB yang
sedikit positif. Jarak ke batas atas 12,4 dB masih ±12,6 dB.

### 3. Ablation tiap jalur (≥ 2, seed 1)

**Ablation wajib — sebelum vs sesudah koreksi protokol** (dikerjakan pada sisi label,
jalur RNN, konfigurasi akhir seed 1; `models/123450088/ablation_protokol.py`):

| Mode protokol | val_acc | macro-F1 | Benar | Keterangan |
|---|---:|---:|---:|---|
| **sebelum** (4,0 dtk utuh, tanpa tapis) | **0,2250** | **0,2184** | 9/40 | Jendela penuh + tanpa HPF 80 Hz |
| **sesudah** (3,0 dtk + HPF 80 Hz) | 0,1000 | 0,0573 | 4/40 | Protokol resmi Sprint 2 |

**Ablation arsitektur per jalur** (ringkas; rincian di `models/<nim>/catatan.md`):

| Jalur | Variasi ablation | Hasil kunci |
|---|---|---|
| TL (122450021) | full_freeze, unfreeze_all, tanpa_masker | 0,1250 (acuan) vs 0,1250 / 0,1000 / 0,1000 |
| CNN (123450074) | tanpa_masker, masker_sigmoid, base_ch 16/64, geser +2 | 0,1500 (acuan) vs 0,1000 / 0,1000 / 0,0750 / 0,0500 / 0,1500 |
| AE (123450082) | geser +2 (A0 vs A1); Wiener vs AE (W0 vs W1) | pencocokan 0,0% → 11,8%; ΔSI-SDR −0,2854 → −0,2396 |
| RNN (123450088) | tanpa_masker, LSTM→GRU, hidden 32/128, 1→2 lapis | 0,1500 (acuan) vs 0,1500 / 0,0750 / 0,0250 / 0,0500 / 0,0250 |

## Analisis

**Fakta.** (a) Semua ΔSI-SDR negatif kecuali pada SNR −5 dB. (b) Semua akurasi perintah
0,05–0,15, di sekitar peluang acak 0,10. (c) Energi audio hampir tidak berubah mengikuti
aktuator: RMS kipas 0/pompa 0 = 0,0555; kipas 255/pompa 200 = 0,0568.

**Interpretasi.** Bising kipas/pompa pada sesi ini nyaris tidak terekam di mikrofon, sehingga
pasangan bersih–bising yang dipakai pelatihan hampir seluruhnya sintetis. Model belajar
memisahkan bising sintetis, bukan bising mesin yang sebenarnya — karena itu tidak ada
peningkatan pada data validasi nyata. Wiener kuat relatif terhadap DL karena bising harian
bersifat tunak, kondisi yang memang cocok untuk penapisan klasik; namun ia pun belum
menaikkan SI-SDR.

**Interpretasi ablation protokol.** Mode `sebelum` memberi 9/40 benar vs `sesudah` 4/40.
Selisih 5 jawaban. Dugaan: tapis HPF 80 Hz membuang energi frekuensi rendah yang masih
membawa sebagian informasi pembeda, dan pemotongan 1 detik awal membuang transien awal
ucapan. **Namun kedua nilai masih di sekitar peluang acak**, sehingga ini belum cukup untuk
menyimpulkan koreksi merugikan; perlu uji dengan penutur dan bising yang lebih beragam.

**Dugaan yang belum diuji.** Bahwa dengan bising mesin yang benar-benar terekam, DL akan
melampaui Wiener. Ini belum bisa dibuktikan pada data Sprint 1.

**Klarifikasi terhadap catatan pembimbing.** Catatan menyebut "AE/CNN menaikkan SI-SDR
~10 dB" dan "uji P01 belum dievaluasi". Pada repo ini, hasil terukur AE adalah **−0,24 dB**
(bukan +10 dB), dan partisipan uji yang diisolasi adalah **P06** (P01–P04 latih, P05
validasi) sesuai `src/protokol/PROTOKOL.md` baris 14 dan 22. Angka pada laporan ini memakai
hasil repo apa adanya.

## Rekomendasi

**Jalur B-min: AE (Small U-Net 2-kanal).** Alasan: satu-satunya jalur yang keluarannya
berupa sinyal bersih (sesuai tujuan purwarupa), ΔSI-SDR terbaik di tim (−0,2396 vs Wiener
−0,2854 dB), paling ringan (34,19 KB, 7.979 parameter), latensi 3,57 ms per klip 3 detik.
Batas berlaku: ΔSI-SDR masih negatif, jadi AE belum layak sebagai pembersih produksi pada
data ini; pilihan didasarkan pada ukuran, latensi, dan kesesuaian tujuan.

Alternatif bila latensi diutamakan: **RNN kausal** (akurasi perintah tertinggi 0,1167,
durasi latih ~11 s), tetapi belum punya artefak ONNX terukur dan ΔSI-SDR tidak terdefinisi.

**Rencana lanjut:** (1) rekam ulang dengan bising mesin yang benar-benar terdengar di
mikrofon; (2) evaluasi uji P06 sekali di sprint akhir bila pembimbing mengizinkan;
(3) bandingkan DL vs Wiener pada domain bising nyata, bukan sintetis.

### Inferensi: jalur terpilih dan biayanya

- Artefak `models/123450082/ae_final.onnx`: **34,19 KB**, opset 17.
- Skrip inferensi: `models/123450088/inferensi_ae.py` (memuat `run.py` AE sebagai modul).
- Latensi median per klip 3 detik, 1 inti CPU: **11–13 ms** ONNX, **19–24 ms** end-to-end.
- Contoh prediksi vs label: 5 baris di `README.md` bagian "Inferensi (artefak ONNX)".

## Pembagian kerja

| Anggota | NIM | Jalur | Ablation yang dikerjakan | Bagian laporan |
|---|---|---|---|---|
| Lisa Diani Amelia | 122450021 | TL (MobileNetV2) | full_freeze, unfreeze_all, tanpa_masker | Baris TL di tabel Hasil; verifikasi angka |
| Lutfia | 123450074 | CNN 2D | tanpa_masker, masker_sigmoid, base_ch 16/64, geser +2, Wiener vs CNN | Baris CNN + analisis per kondisi aktuator |
| Nayla | 123450082 | AE (Small U-Net) | geser +2 (A0/A1), Wiener vs AE (W0/W1) | Baris AE + tabel SI-SDR per SNR |
| Ali Aristo Muthahhari Parisi | 123450088 | RNN (LSTM) | tanpa_masker, LSTM→GRU, hidden 32/128, 2 lapis, **protokol sebelum vs sesudah** | Penyusun dokumen; baris RNN + ablation protokol + rekomendasi B-min |

Komponen yang tidak tersedia: artefak ONNX untuk TL, CNN, dan RNN belum dibuat, sehingga
kolom ukuran/latensi ketiga jalur itu bertanda "tidak diukur". Dampaknya: perbandingan
ukuran/latensi antar-jalur hanya lengkap untuk AE dan Wiener.
