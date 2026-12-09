"""Pemotong jendela & filter praproses audio — Tim 15 (Ruang Cerdas 5 Volt).

Aturan protokol Sprint 2 (koreksi penuh, ``koreksi=True`` / ``TIM15_PROTOKOL=sesudah``):
    - setiap kondisi berdurasi 4,0 detik pada laju cuplik 16 kHz;
    - 1,0 detik pertama dibuang (transien akselerasi kipas/pompa & jeda awal bicara);
    - sisa 3,0 detik (48.000 sampel) diberi penghilangan DC dan tapis lolosan tinggi
      (*high-pass filter*) 80 Hz untuk meredam dengung motor frekuensi rendah;
    - tersedia sakelar mode ``sebelum`` (4,0 detik utuh tanpa pemotongan/filter)
      untuk eksperimen ablation sebelum vs sesudah koreksi protokol.
"""
from __future__ import annotations

import os

import numpy as np

SR_BAWAAN = 16000
BUANG_AWAL_DETIK = 1.0
DURASI_KONDISI_DETIK = 4.0
DURASI_EFEKTIF_DETIK = 3.0
HPF_CUTOFF_HZ = 80.0


def mode_protokol(mode: str | None = None) -> str:
    """Kembalikan mode protokol aktif: ``'sesudah'`` (bawaan) atau ``'sebelum'``."""
    nilai = (mode if mode is not None else os.environ.get("TIM15_PROTOKOL", "sesudah")).strip().lower()
    if nilai not in {"sesudah", "sebelum"}:
        raise ValueError(f"TIM15_PROTOKOL harus 'sesudah' atau 'sebelum', ditemukan: {nilai!r}")
    return nilai


def filter_praproses(
    sinyal: np.ndarray,
    sr: int = SR_BAWAAN,
    cutoff_hz: float = HPF_CUTOFF_HZ,
) -> np.ndarray:
    """Hilangkan offset DC dan redam bising frekuensi rendah di bawah ``cutoff_hz``."""
    x = np.asarray(sinyal, dtype=np.float32).ravel()
    if len(x) < 16 or cutoff_hz <= 0 or cutoff_hz >= sr / 2:
        return x - np.mean(x, dtype=np.float32) if len(x) else x

    x_dc = x - np.mean(x, dtype=np.float32)
    try:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
        y = sosfiltfilt(sos, x_dc).astype(np.float32)
        return y
    except Exception:
        # Cadangan penapis orde-1 murni NumPy jika SciPy tidak tersedia
        rc = 1.0 / (2.0 * np.pi * cutoff_hz)
        dt = 1.0 / float(sr)
        alpha = rc / (rc + dt)
        y = np.empty_like(x_dc)
        y[0] = x_dc[0]
        for i in range(1, len(x_dc)):
            y[i] = alpha * (y[i - 1] + x_dc[i] - x_dc[i - 1])
        return y


def potong(
    sinyal: np.ndarray,
    sr: int = SR_BAWAAN,
    buang_awal: float = BUANG_AWAL_DETIK,
    durasi_target: float | None = DURASI_EFEKTIF_DETIK,
) -> np.ndarray:
    """Buang bagian awal sinyal, lalu potong atau pad hingga panjang target."""
    sinyal = np.asarray(sinyal, dtype=np.float32).ravel()
    n_buang = int(round(buang_awal * sr))
    sisa = sinyal[n_buang:] if len(sinyal) > n_buang else np.zeros(0, dtype=np.float32)

    if durasi_target is None:
        return sisa

    n_target = int(round(durasi_target * sr))
    if len(sisa) >= n_target:
        return sisa[:n_target]
    hasil = np.zeros(n_target, dtype=np.float32)
    hasil[: len(sisa)] = sisa
    return hasil


def potong_sesuai_mode(
    sinyal: np.ndarray,
    sr: int = SR_BAWAAN,
    koreksi: bool | None = None,
) -> np.ndarray:
    """Terapkan jendela & filter sesuai sakelar protokol (sesudah vs sebelum koreksi)."""
    pakai_koreksi = (mode_protokol() == "sesudah") if koreksi is None else bool(koreksi)
    if pakai_koreksi:
        jendela = potong(sinyal, sr=sr, buang_awal=BUANG_AWAL_DETIK, durasi_target=DURASI_EFEKTIF_DETIK)
        return filter_praproses(jendela, sr=sr, cutoff_hz=HPF_CUTOFF_HZ)
    return potong(sinyal, sr=sr, buang_awal=0.0, durasi_target=DURASI_KONDISI_DETIK)


def potong_batch(
    daftar: list[np.ndarray],
    sr: int = SR_BAWAAN,
    buang_awal: float = BUANG_AWAL_DETIK,
    durasi_target: float | None = DURASI_EFEKTIF_DETIK,
) -> np.ndarray:
    """Potong sekumpulan sinyal menjadi satu array 2D [N, n_sampel]."""
    return np.stack([potong(s, sr, buang_awal, durasi_target) for s in daftar], axis=0)


if __name__ == "__main__":
    sr = SR_BAWAAN
    t = np.arange(int(DURASI_KONDISI_DETIK * sr)) / sr
    uji = 0.05 * np.random.default_rng(1).standard_normal(len(t)).astype(np.float32)
    ucapan = (t >= 1.4) & (t <= 2.2)
    uji[ucapan] += 0.3 * np.sin(2 * np.pi * 300 * t[ucapan]).astype(np.float32)

    hasil = potong(uji, sr=sr, durasi_target=DURASI_EFEKTIF_DETIK)
    print(f"masukan : {len(uji)} sampel ({len(uji) / sr:.2f} detik)")
    print(f"keluaran: {len(hasil)} sampel ({len(hasil) / sr:.2f} detik)")
    assert len(hasil) == int(DURASI_EFEKTIF_DETIK * sr), "hasil harus tepat 3 detik"
    assert np.allclose(hasil, uji[sr:]), "isi hasil harus sisa setelah 1 detik pertama"

    sebelum = potong_sesuai_mode(uji, sr=sr, koreksi=False)
    sesudah = potong_sesuai_mode(uji, sr=sr, koreksi=True)
    assert len(sebelum) == int(DURASI_KONDISI_DETIK * sr), "mode sebelum koreksi harus 4 detik utuh"
    assert len(sesudah) == int(DURASI_EFEKTIF_DETIK * sr), "mode sesudah koreksi harus 3 detik"
    print("[OK] pemotong: 1 detik awal dibuang, sisa 3 detik valid (+ sakelar sebelum/sesudah)")
