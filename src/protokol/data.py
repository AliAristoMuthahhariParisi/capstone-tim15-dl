"""Pemuat data kasus Tim 15 — pembersihan ucapan dari bising mesin.

Kontrak starter (dipakai ``src.common.evaluate``):
    TUGAS = "klasifikasi"
    muat() -> (X_train, y_train, X_val, y_val, X_test, y_test)

Aturan protokol tim yang ditegakkan di modul ini:
1. Pemotongan jendela: membuang 1,0 detik pertama tiap kondisi (sisa 3,0 detik)
   lewat ``src.protokol.pemotong``.
2. Ekstraksi fitur: spektrogram log-magnitudo STFT (32 frame x 40 bin frekuensi).
3. Pemisahan per penutur (Group split): penutur pada data latih, validasi, dan uji
   terpisah sepenuhnya (P01-P04 latih, P05 validasi, P06 uji) dan diverifikasi
   otomatis dengan assertion agar tidak ada satuan pemisahan yang bocor.
4. Normalisasi: rata-rata dan simpangan baku dihitung HANYA dari data latih
   (``X_train``), lalu diterapkan ke validasi dan uji.

Dua sumber data yang didukung:
- Folder sesi asli (``TIM15_SESI`` atau ``data/sesi/*/label.csv``) berisi ``audio/*.wav``.
- Jadwal simulasi gladi (``sesi-simulasi/tim-15-*/jadwal.csv``) untuk uji pipeline.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from src.common import split
from src.protokol import pemotong

AKAR = Path(__file__).resolve().parents[2]
TUGAS = "klasifikasi"

KALIMAT = [
    "nyalakan kipas sekarang",
    "matikan lampu meja",
    "pompa berhenti",
    "kipas lebih pelan",
    "lampu lebih terang",
    "semua alat mati",
    "nyalakan pompa sebentar",
    "kipas paling kencang",
    "batalkan perintah tadi",
    "meja siap dipakai",
]

SR = pemotong.SR_BAWAAN
N_FFT = 512
N_BIN = 40
N_FRAME = 32

_sumber = "belum dimuat"
_mode_aktif = "sesudah"
_ringkasan_split: dict[str, list[str]] = {}


def sumber_data() -> str:
    return _sumber


def mode_aktif() -> str:
    """Kembalikan mode protokol terakhir saat ``muat()`` dipanggil ('sesudah' / 'sebelum')."""
    return _mode_aktif


def ringkasan_split() -> dict[str, list[str]]:
    """Kembalikan daftar penutur unik pada masing-masing bagian latih, validasi, dan uji."""
    return _ringkasan_split


# --------------------------------------------------------------------------- fitur
def ciri(sinyal: np.ndarray, sr: int = SR) -> np.ndarray:
    """Ekstrak spektrogram log-magnitudo (32 frame x 40 bin) dari jendela 3 detik."""
    x = np.asarray(sinyal, dtype=np.float32).ravel()
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    jendela = np.hanning(N_FFT).astype(np.float32)
    mulai = np.linspace(0, max(0, len(x) - N_FFT), N_FRAME).astype(int)
    bingkai = np.stack([x[i : i + N_FFT] * jendela for i in mulai])
    spek = np.abs(np.fft.rfft(bingkai, axis=1)).astype(np.float32)
    tepi = np.linspace(0, spek.shape[1], N_BIN + 1).astype(int)
    hasil = np.stack(
        [spek[:, tepi[b] : max(tepi[b] + 1, tepi[b + 1])].mean(axis=1) for b in range(N_BIN)],
        axis=1,
    )
    return np.log1p(hasil).astype(np.float32)


# --------------------------------------------------------------------------- simulasi jadwal
def _kalimat_jadi_sinyal(indeks: int, kipas: float, pompa: float, no_kondisi: int, sr: int = SR) -> np.ndarray:
    """Bangkitkan sinyal 4 detik untuk uji pipeline dari satu baris jadwal simulasi."""
    rng = np.random.default_rng(1000 + no_kondisi)
    n = int(pemotong.DURASI_KONDISI_DETIK * sr)
    t = np.arange(n) / sr
    x = np.zeros(n, dtype=np.float32)

    f0 = 110 + 20 * indeks
    durasi = 0.7 + 0.06 * len(KALIMAT[indeks])
    i0 = int(2.5 * sr)
    i1 = min(n, i0 + int(durasi * sr))
    tt = t[i0:i1] - t[i0]
    ucapan = sum(0.45 / (k + 1) * np.sin(2 * np.pi * f0 * (k + 1) * tt) for k in range(3))
    x[i0:i1] += ucapan.astype(np.float32) * np.hanning(i1 - i0).astype(np.float32)

    if kipas and float(kipas) > 0:
        x += (0.10 * rng.standard_normal(n) + 0.04 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    if pompa and float(pompa) > 0:
        x += (0.06 * rng.standard_normal(n) + 0.07 * np.sin(2 * np.pi * 70 * t)).astype(np.float32)
    return x


def _dari_jadwal(berkas: Path, koreksi: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with berkas.open(encoding="utf-8-sig") as f:
        baris = list(csv.DictReader(f))
    X, y, grup = [], [], []
    for i, b in enumerate(baris):
        nama = str(b["kalimat"]).strip().lower()
        idx = KALIMAT.index(nama) if nama in KALIMAT else 0
        no_k = int(b.get("no", i + 1))
        sinyal = _kalimat_jadi_sinyal(idx, float(b.get("kipas", 0)), float(b.get("pompa", 0)), no_k)
        jendela = pemotong.potong_sesuai_mode(sinyal, sr=SR, koreksi=koreksi)
        X.append(ciri(jendela, sr=SR))
        y.append(idx)
        grup.append(str(b.get("partisipan", "P01")).strip())
    return np.stack(X), np.asarray(y, np.int64), np.asarray(grup)


# --------------------------------------------------------------------------- sesi asli (.wav + label.csv)
def _folder_sesi() -> Path | None:
    env = os.environ.get("TIM15_SESI")
    if env and (Path(env) / "label.csv").exists():
        return Path(env)
    if (AKAR / "data" / "label.csv").exists():
        return AKAR / "data"
    for kandidat in sorted((AKAR / "data" / "sesi").glob("*/label.csv")):
        return kandidat.parent
    for kandidat in sorted(AKAR.glob("tim15_sesi-*/sesi-*/label.csv")):
        return kandidat.parent
    return None


def _ekstrak_sinyal_sesi(folder: Path, baris: dict, daftar_audio: list[dict]) -> np.ndarray:
    """Ambil segmen 4 detik 16 kHz dari potongan audio 60 detik sesuai ``t_mulai_host``."""
    tm = float(baris.get("t_mulai_host", 0))
    durasi = pemotong.DURASI_KONDISI_DETIK
    ta = tm + durasi
    potongan = []
    for a in daftar_audio:
        if a["t_selesai"] <= tm or a["t_mulai"] >= ta:
            continue
        mulai_idx = max(0, int(round((tm - a["t_mulai"]) * a["sr"])))
        akhir_idx = min(a["n"], int(round((ta - a["t_mulai"]) * a["sr"])))
        potongan.append(a["audio_data"][mulai_idx:akhir_idx])

    sinyal_48k = np.concatenate(potongan) if potongan else np.zeros(int(round(durasi * 48000)), dtype=np.float32)
    sinyal_16k = sinyal_48k[::3]
    target_len = int(round(durasi * SR))
    if len(sinyal_16k) < target_len:
        return np.pad(sinyal_16k, (0, target_len - len(sinyal_16k)))
    return sinyal_16k[:target_len]


def _muat_daftar_audio(berkas_indeks: Path, folder_audio: Path) -> list[dict]:
    import wave

    daftar_audio = []
    with berkas_indeks.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            daftar_audio.append({
                "berkas": r["berkas"],
                "t_mulai": float(r["t_mulai_host"]),
                "sr": int(r["sample_rate"]),
                "n": int(r["jumlah_sampel"]),
                "path": folder_audio / r["berkas"],
            })

    for a in daftar_audio:
        a["t_selesai"] = a["t_mulai"] + a["n"] / a["sr"]
        with wave.open(str(a["path"]), "rb") as w:
            raw = w.readframes(a["n"])
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if w.getnchannels() > 1:
                pcm = pcm.reshape(-1, w.getnchannels()).mean(axis=1)
            a["audio_data"] = pcm
    return daftar_audio


def _dari_sesi(folder: Path, koreksi: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import wave

    label_path = folder / "label.csv"
    label = list(csv.DictReader(label_path.open(encoding="utf-8-sig")))
    if not label:
        raise ValueError(f"{label_path} kosong")

    kolom_kalimat = next((k for k in label[0] if "kalimat" in k.lower() or "kata" in k.lower()), None)
    if kolom_kalimat is None:
        raise ValueError("label.csv tidak memiliki kolom kalimat/kata")
    kolom_penutur = next((k for k in label[0] if "partisipan" in k.lower() or "penutur" in k.lower()), None)

    # Lokasi folder audio
    folder_audio = folder / "audio"
    if not folder_audio.exists():
        for kandidat in [
            AKAR / "data" / "audio",
            AKAR / "tim15_sesi-20261117-071715" / "sesi-20261117-071715" / "audio",
            Path(os.environ.get("TIM15_AUDIO", "")),
        ]:
            if kandidat.exists():
                folder_audio = kandidat
                break

    # Kasus 1: Menggunakan audio_index.csv (rekaman kontinu meja ber-chunk)
    berkas_indeks = folder / "audio_index.csv"
    if not berkas_indeks.exists():
        berkas_indeks = AKAR / "data" / "audio_index.csv"

    if berkas_indeks.exists() and folder_audio.exists():
        daftar_audio = _muat_daftar_audio(berkas_indeks, folder_audio)
        X, y, grup = [], [], []
        for baris in label:
            sinyal_16k = _ekstrak_sinyal_sesi(folder, baris, daftar_audio)
            jendela = pemotong.potong_sesuai_mode(sinyal_16k, sr=SR, koreksi=koreksi)
            X.append(ciri(jendela, sr=SR))

            nama = str(baris[kolom_kalimat]).strip().lower()
            y.append(KALIMAT.index(nama) if nama in KALIMAT else 0)
            penutur = str(baris[kolom_penutur]).strip() if kolom_penutur else "P01"
            grup.append(penutur)

        return np.stack(X), np.asarray(y, np.int64), np.asarray(grup)

    # Kasus 2: Berkas audio individual per baris (1 berkas wav per baris)
    audio = sorted(folder_audio.glob("*.wav")) if folder_audio.exists() else []
    if len(audio) != len(label):
        raise ValueError(f"jumlah berkas audio ({len(audio)}) != jumlah baris label ({len(label)})")

    X, y, grup = [], [], []
    for baris, berkas in zip(label, audio):
        with wave.open(str(berkas), "rb") as w:
            sr = w.getframerate()
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            if w.getnchannels() > 1:
                raw = raw.reshape(-1, w.getnchannels()).mean(axis=1)
        jendela = pemotong.potong_sesuai_mode(raw, sr=sr, koreksi=koreksi)
        X.append(ciri(jendela, sr=sr))
        nama = str(baris[kolom_kalimat]).strip().lower()
        y.append(KALIMAT.index(nama) if nama in KALIMAT else 0)
        penutur = str(baris[kolom_penutur]).strip() if kolom_penutur else berkas.stem.split("_")[0]
        grup.append(penutur)
    return np.stack(X), np.asarray(y, np.int64), np.asarray(grup)


# --------------------------------------------------------------------------- split & normalisasi
def _pisah_per_penutur(grup: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pisahkan indeks latih, validasi, dan uji berdasarkan satuan penutur (disjoint)."""
    penutur_unik = sorted(set(grup.tolist()))
    if len(penutur_unik) < 3:
        raise ValueError(f"Minimal butuh 3 penutur untuk split latih/val/uji, ditemukan: {penutur_unik}")

    penutur_uji = {penutur_unik[-1]}          # mis. P06 untuk data uji
    penutur_val = {penutur_unik[-2]}          # mis. P05 untuk validasi
    penutur_latih = set(penutur_unik[:-2])    # mis. P01..P04 untuk latih

    idx_tr = np.where(np.isin(grup, list(penutur_latih)))[0]
    idx_va = np.where(np.isin(grup, list(penutur_val)))[0]
    idx_te = np.where(np.isin(grup, list(penutur_uji)))[0]
    return idx_tr, idx_va, idx_te


def periksa_anti_bocor(grup: np.ndarray, idx_tr: np.ndarray, idx_va: np.ndarray, idx_te: np.ndarray) -> None:
    """Pastikan tidak ada satu pun penutur yang muncul di latih, validasi, atau uji sekaligus."""
    s_tr = set(grup[idx_tr].tolist())
    s_va = set(grup[idx_va].tolist())
    s_te = set(grup[idx_te].tolist())

    assert s_tr.isdisjoint(s_te), f"Kebocoran penutur antara latih dan uji: {s_tr & s_te}"
    assert s_tr.isdisjoint(s_va), f"Kebocoran penutur antara latih dan validasi: {s_tr & s_va}"
    assert s_va.isdisjoint(s_te), f"Kebocoran penutur antara validasi dan uji: {s_va & s_te}"


def _normalisasi_dari_latih(
    X_tr: np.ndarray, X_va: np.ndarray, X_te: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hitung mean & std hanya dari X_train (per bin frekuensi), terapkan ke semua split."""
    rata2 = X_tr.mean(axis=(0, 1), keepdims=True)
    simpangan = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    return (
        ((X_tr - rata2) / simpangan).astype(np.float32),
        ((X_va - rata2) / simpangan).astype(np.float32),
        ((X_te - rata2) / simpangan).astype(np.float32),
    )


# --------------------------------------------------------------------------- kontrak utama
def muat(
    koreksi: bool | None = None,
    geser_label: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kembalikan (X_train, y_train, X_val, y_val, X_test, y_test) terpisah per penutur.

    Sakelar protokol:
        - ``koreksi=True`` (atau env ``TIM15_PROTOKOL=sesudah``, bawaan): buang 1,0 dtk + HPF 80 Hz.
        - ``koreksi=False`` (atau env ``TIM15_PROTOKOL=sebelum``): 4,0 dtk utuh tanpa tapis/pemotongan.
        - ``geser_label`` (atau env ``TIM15_GESER_LABEL``, bawaan 0): uji sensitivitas geser label latih.
    """
    global _sumber, _mode_aktif, _ringkasan_split

    pakai_koreksi = (pemotong.mode_protokol() == "sesudah") if koreksi is None else bool(koreksi)
    geser = int(os.environ.get("TIM15_GESER_LABEL", "0")) if geser_label is None else int(geser_label)
    _mode_aktif = "sesudah" if pakai_koreksi else "sebelum"

    folder = _folder_sesi()
    if folder is not None:
        X, y, grup = _dari_sesi(folder, koreksi=pakai_koreksi)
        _sumber = f"sesi asli: {folder.name} [protokol={_mode_aktif}]"
    else:
        kandidat = sorted((AKAR / "sesi-simulasi").glob("tim-15-*/jadwal.csv"))
        if not kandidat:
            raise FileNotFoundError(
                "Tidak ada data. Jalankan `python src/gladi_simulasi.py` dulu, "
                "atau set TIM15_SESI ke folder sesi hasil meja.py."
            )
        X, y, grup = _dari_jadwal(kandidat[-1], koreksi=pakai_koreksi)
        _sumber = f"jadwal simulasi: {kandidat[-1].parent.name} [protokol={_mode_aktif}]"

    idx_tr, idx_va, idx_te = _pisah_per_penutur(grup)
    periksa_anti_bocor(grup, idx_tr, idx_va, idx_te)

    _ringkasan_split = {
        "latih": sorted(set(grup[idx_tr].tolist())),
        "validasi": sorted(set(grup[idx_va].tolist())),
        "uji": sorted(set(grup[idx_te].tolist())),
    }

    X_tr, X_va, X_te = _normalisasi_dari_latih(X[idx_tr], X[idx_va], X[idx_te])
    y_tr = (y[idx_tr] + geser) % len(KALIMAT) if geser else y[idx_tr]
    return X_tr, y_tr, X_va, y[idx_va], X_te, y[idx_te]


def ekspor_contoh_wav(folder_out: Path | None = None) -> tuple[Path, Path]:
    """Ekspor sepasang contoh WAV validasi (P05) sebelum vs sesudah koreksi untuk contoh inferensi."""
    import wave

    folder = _folder_sesi()
    if folder is None or not (AKAR / "data" / "audio").exists():
        raise FileNotFoundError("Folder audio sesi primer tidak ditemukan.")

    label = list(csv.DictReader((folder / "label.csv").open(encoding="utf-8-sig")))
    daftar_audio = _muat_daftar_audio(AKAR / "data" / "audio_index.csv", AKAR / "data" / "audio")
    baris_p05 = next(r for r in label if r["partisipan"] == "P05" and int(r["kipas"]) == 255)
    sig_4s = _ekstrak_sinyal_sesi(folder, baris_p05, daftar_audio)

    sig_sebelum = pemotong.potong_sesuai_mode(sig_4s, sr=SR, koreksi=False)
    sig_sesudah = pemotong.potong_sesuai_mode(sig_4s, sr=SR, koreksi=True)

    tujuan = folder_out or (AKAR / "results" / "contoh_inferensi")
    tujuan.mkdir(parents=True, exist_ok=True)
    p_sebelum = tujuan / "contoh_p05_sebelum.wav"
    p_sesudah = tujuan / "contoh_p05_sesudah.wav"

    for path, arr in [(p_sebelum, sig_sebelum), (p_sesudah, sig_sesudah)]:
        pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm16.tobytes())
    return p_sebelum, p_sesudah


must = muat


if __name__ == "__main__":
    import sys

    if "--ekspor-wav" in sys.argv:
        p1, p2 = ekspor_contoh_wav()
        print("Ekspor contoh WAV validasi P05:", p1.relative_to(AKAR), "&", p2.relative_to(AKAR))
    Xtr, ytr, Xva, yva, Xte, yte = muat()
    info = ringkasan_split()
    print(f"sumber      : {sumber_data()}")
    print(f"latih       : X {Xtr.shape} {Xtr.dtype} · y {ytr.shape} · penutur {info['latih']}")
    print(f"validasi    : X {Xva.shape} · y {yva.shape} · penutur {info['validasi']}")
    print(f"uji         : X {Xte.shape} · y {yte.shape} · penutur {info['uji']}")
    print(f"stat latih  : mean={float(Xtr.mean()):.4f}, std={float(Xtr.std()):.4f}")
    print("[OK] verifikasi anti-bocor penutur lulus (latih, validasi, uji terpisah sempurna)")
