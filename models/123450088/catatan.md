# Catatan Desain & Eksperimen Model: RNN LSTM (Jalur RNN)

* **Nama:** Ali Aristo Muthahhari Parisi
* **NIM:** `123450088`
* **Jalur Metode:** RNN (LSTM dengan Penaksir Masker Waktu-Frekuensi)
* **Dataset:** Data primer meja laboratorium `sesi-20261117-071715` (160 latih, 40 validasi, 40 uji)
* **Kasus Tim:** Pembersihan ucapan dari bising mesin (Ruang Cerdas 5 Volt)

---

## 1. Arsitektur Model

Model menggunakan **LSTM satu lapis** dengan **kepala penaksir masker per frame**, total **27.851 parameter**:

1. **LSTM (`nn.LSTM`)**
   * Masukan `[B, 32, 40]` — 32 frame waktu, 40 bin frekuensi dari spektrogram log-magnitudo terstandar.
   * `input_size = 40`, `hidden_size = 64`, `num_layers = 1`, `batch_first = True`.
   * Mengubah deret frame menjadi representasi tersembunyi `[B, 32, 64]` yang menangkap dinamika temporal ucapan.

2. **Kepala Penaksir Masker**
   * `Linear(64, 1)` + `Sigmoid` menghasilkan satu bobot atenuasi per frame (`[B, 32, 1]`).
   * Bobot dikalikan ke keluaran LSTM, sehingga frame yang didominasi bising kipas/pompa ditekan sebelum dirangkum.

3. **Kepala Klasifikasi**
   * *Mean-pooling* atas 32 frame menjadi vektor `[B, 64]`.
   * `Dropout(p = 0.2)` → `Linear(64, 10)` menghasilkan logit untuk 10 kelas kalimat perintah.

Arsitektur dibangun oleh fungsi `bangun_rnn()` dengan parameter `hidden`, `layers`, `bidir`, `pakai_masker`, `dropout`, dan `sel` (lstm/gru). Parameter ini diekspos lewat CLI `run.py` supaya pencarian hyperparameter dan ablation dijalankan dengan **kode yang sama**, bukan salinan terpisah.

---

## 2. Alasan Optimizer & Regularisasi

* **Optimizer:** `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`). Pada LSTM dengan 27 ribu parameter dan hanya 160 sampel latih, laju belajar adaptif mempercepat konvergensi, sedangkan *decoupled weight decay* menjaga regularisasi $L_2$ tidak terdistorsi oleh estimasi momen gradien.
* **Regularisasi:**
  1. **Dropout** sebelum lapisan klasifikasi untuk mencegah adaptasi bersama fitur penutur tertentu. Nilai akhir **0.2** dipilih dari pencarian hyperparameter di bagian 3.
  2. **Weight Decay (`1e-4`)** menjaga bobot tetap kecil.
  3. **Masker sigmoid** berfungsi sebagai pembatas informasi: frame bising ditekan sebelum dirangkum.

---

## 3. Pencarian Hyperparameter

Dijalankan pada data primer meja, split protokol latih P01–P04 / validasi P05, **60 epoch, seed 1** (sesuai ketentuan: pencarian hyperparameter cukup satu seed). Yang divariasikan: `hidden_size` dan `dropout`.

| hidden | dropout | Val Accuracy | Val Macro-F1 | Keterangan |
| :---: | :---: | :---: | :---: | :--- |
| 32 | 0.2 | 0.0250 | 0.0083 | di bawah acak |
| 32 | 0.3 | 0.0250 | 0.0091 | di bawah acak |
| 32 | 0.5 | 0.0750 | 0.0545 | masih di bawah acak |
| **64** | **0.2** | **0.1500** | **0.1119** | **konfigurasi akhir terpilih** |
| 64 | 0.3 | 0.1250 | 0.0873 | konfigurasi Sprint 1 |
| 64 | 0.5 | 0.1250 | 0.0836 | regularisasi terlalu kuat |
| 128 | 0.2 | 0.0500 | 0.0450 | kapasitas berlebih, overfitting |
| 128 | 0.3 | 0.0750 | 0.0852 | overfitting |
| 128 | 0.5 | 0.0500 | 0.0432 | overfitting |

*Analisis:* `hidden = 64` dengan `dropout = 0.2` memberi hasil terbaik (0.1500). Hidden 32 terlalu kecil untuk menangkap pola, sedangkan hidden 128 dengan 160 sampel latih justru menghafal data latih. Penurunan dropout dari 0.3 ke 0.2 menaikkan val_acc seed 1 dari 0.1250 ke 0.1500.

*Peringatan tafsir:* dengan 40 contoh validasi, satu jawaban benar bernilai 0.025. Selisih 0.1500 vs 0.1250 hanya **1 jawaban**, dan selisih 0.1500 vs 0.1000 hanya **2 jawaban**. Semua angka berada di kisaran 0.025–0.150, yaitu **di sekitar peluang acak 10 kelas (0.10)**. Jadi konfigurasi ini dipilih sebagai yang terbaik *pada data yang ada*, bukan bukti bahwa model sudah belajar dengan baik.

---

## 4. Ablation Study (≥ 2)

Diukur relatif terhadap konfigurasi akhir (`hidden = 64`, `dropout = 0.2`), 60 epoch, seed 1:

| Variasi | Val Accuracy | Val Macro-F1 | Selisih acc vs acuan | Analisis |
| :--- | :---: | :---: | :---: | :--- |
| **Model lengkap** (LSTM 64 + masker, dropout 0.2) | **0.1500** | 0.1119 | — | Acuan |
| **Ablasi A: tanpa kepala masker** | 0.1500 | **0.1483** | 0.0000 | Masker tidak menambah akurasi; macro-F1 malah lebih tinggi tanpa masker. Artinya kepala masker belum memberi manfaat terukur pada data ini. |
| **Ablasi B: LSTM → GRU** | 0.0750 | 0.0629 | −0.0750 | GRU lebih buruk pada jumlah parameter setara, kemungkinan karena kapasitasnya lebih kecil untuk 60 epoch. |
| **Ablasi C: hidden 64 → 32** | 0.0250 | 0.0083 | −0.1250 | Kapasitas terlalu kecil. |
| **Ablasi D: hidden 64 → 128** | 0.0500 | 0.0450 | −0.1000 | Kapasitas berlebih, menghafal data latih. |
| **Ablasi E: 1 lapis → 2 lapis** | 0.0250 | 0.0200 | −0.1250 | Dua lapis tidak terbantu dengan 160 sampel. |

Kesimpulan ablation: **komponen yang paling berpengaruh adalah ukuran hidden**, bukan kepala masker. Masker bisa dilepas tanpa kerugian pada data ini — temuan yang jujur dan penting untuk laporan tim.

---

## 5. Hasil 3 Seed Konfigurasi Akhir

Konfigurasi akhir: **LSTM 1 lapis, hidden 64, masker aktif, dropout 0.2, 60 epoch, AdamW lr 1e-3 wd 1e-4**.

| Seed | Val Accuracy | Val Macro-F1 | Durasi (detik) | Berkas Metrik |
| :---: | :---: | :---: | :---: | :--- |
| **Seed 1** | **0.1500** | **0.1119** | 11.0 s | `results/123450088/metrics.json` |
| Seed 2 | 0.1000 | 0.0847 | 10.9 s | `results/123450088/eksperimen/metrics_final_seed2.json` |
| Seed 3 | 0.1000 | 0.1015 | 10.8 s | `results/123450088/eksperimen/metrics_final_seed3.json` |
| **Rerata ± simpangan baku** | **0.1167 ± 0.0236** | **0.0994 ± 0.0112** | ~10.9 s | — |

Seluruh artefak memakai sidik data resmi `data_hash: a565707907851999be537f7e1272a55d`.

### Perbandingan dengan jalur lain pada data yang sama

| Model | Val Accuracy |
| :--- | :---: |
| Baseline Spectral Subtraction / Wiener Filter | 0.0000 (SI-SDR −32.31 dB) |
| CNN 2D (123450074) | 0.1500 |
| **RNN LSTM (123450088), rerata 3 seed** | **0.1167 ± 0.0236** |

---

## 6. Catatan Keterbatasan Data

Akurasi seluruh jalur berada jauh di bawah harapan, dan pemeriksaan menunjukkan penyebabnya ada pada data sesi, bukan pada model:

1. **Profil energi dalam jendela 4 detik hampir datar** (rasio antar-potongan 0,9–1,0). Ucapan manusia seharusnya muncul sebagai ledakan energi 10–30 kali latar.
2. **Energi audio tidak berubah mengikuti aktuator.** RMS rata-rata: kipas 0/pompa 0 = 0.0555; kipas 0/pompa 200 = 0.0584; kipas 255/pompa 0 = 0.0565; kipas 255/pompa 200 = 0.0568.
3. **Sebaran fitur per kelas hampir identik** (rerata −0.105 sampai +0.065 pada skala −2.8..27.5).
4. Regresi logistik mencapai akurasi 1.0 pada data latih sendiri, sehingga fitur tidak rusak — memang tidak ada informasi pembeda yang dapat digeneralisasi ke penutur baru.

Karena itu, seluruh angka di bagian 3–5 harus dibaca sebagai **perilaku model pada data yang bisingnya nyaris tidak terekam**, bukan sebagai ukuran mutu arsitektur.

## 7. Catatan Teknis

* `src.common.evaluate` berjalan normal pada data primer; semua `metrics*.json` ditulis dengan `data_hash a565707907851999be537f7e1272a55d`.
* Hasil pencarian hyperparameter dan ablation disimpan di `results/123450088/eksperimen/` (`metrics_tune_*.json`, `metrics_abl_*.json`, `metrics_final_seed*.json`) supaya **tidak menimpa `metrics.json` resmi** dan tidak menumpuk di folder artefak. `run.py --tag ...` otomatis menulis ke subfolder itu; tanpa `--tag`, hasil ditulis ke `results/123450088/metrics.json`.
* `data/CATATAN-SESI.md` masih mencantumkan `data_hash 288d1dad9a827a418a79826a69f54389` (nilai tanpa parameter split), berbeda dari nilai resmi di atas. Perlu diselaraskan.
* Split memakai `data.muat()`: latih P01–P04, validasi P05, uji P06, terpisah per penutur.
