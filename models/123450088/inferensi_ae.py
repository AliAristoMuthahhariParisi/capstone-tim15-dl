"""Inferensi jalur Autoencoder (AE) dari artefak ONNX — kartu #26, NIM 123450088.

Jalur yang dipilih untuk inferensi: AE (Small U-Net 2-kanal, milik 123450082).
Alasan pemilihan ada di README bagian "Inferensi (artefak ONNX)".

Skrip ini TIDAK melatih ulang dan TIDAK menyalin logika model. Ia memuat
models/123450082/run.py sebagai modul untuk memakai fungsi fitur, pemuat data,
dan metrik yang sama persis dengan saat pelatihan.

Pemakaian:
    python models/123450088/inferensi_ae.py                  # ukuran + latensi + 5 contoh
    python models/123450088/inferensi_ae.py --contoh 3
    python models/123450088/inferensi_ae.py --latensi 100
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

BERKAS_ONNX = AKAR / "models" / "123450082" / "ae_final.onnx"
BERKAS_RUN_AE = AKAR / "models" / "123450082" / "run.py"


def muat_modul_ae():
    """Muat models/123450082/run.py sebagai modul tanpa menjalankan main()."""
    spec = importlib.util.spec_from_file_location("ae_run", BERKAS_RUN_AE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def muat_sesi(berkas_onnx: Path):
    import onnxruntime as ort

    opsi = ort.SessionOptions()
    opsi.intra_op_num_threads = 1  # ukur latensi satu inti
    return ort.InferenceSession(str(berkas_onnx), sess_options=opsi,
                                providers=["CPUExecutionProvider"])


def _fitur(mod, audio_3s: np.ndarray):
    """STFT -> 256 bin -> fitur 2 kanal. Sama dengan proses_batch_stft_ae di run.py."""
    from scipy.signal import stft

    _, _, Z = stft(audio_3s, fs=mod.SR, window="hann", nperseg=mod.N_FFT,
                   noverlap=mod.N_FFT - mod.HOP, padded=False)
    mag = np.abs(Z).astype(np.float32)
    ta = mag.shape[1]
    tp = int(math.ceil(ta / 4) * 4)
    m256 = mag[:256, :]
    if tp > ta:
        m256 = np.pad(m256, ((0, 0), (0, tp - ta)), mode="edge")
    return mod.fitur_2kanal_numpy(m256), Z, mag, ta


def bersihkan(mod, sesi, audio_3s: np.ndarray, nama_input: str) -> np.ndarray:
    """Jalankan AE end-to-end: STFT -> masker rasio -> iSTFT dengan fase campuran."""
    from scipy.signal import istft

    x_np, Z, mag, ta = _fitur(mod, audio_3s)
    mask_256 = sesi.run(None, {nama_input: x_np})[0][0, 0, :, :ta]
    mask_penuh = np.zeros_like(mag, dtype=np.float32)
    mask_penuh[:256, :] = np.clip(mask_256, 0.0, 1.0)
    mask_penuh[256, :] = mask_penuh[255, :]
    _, y_hat = istft(mask_penuh * Z, fs=mod.SR, window="hann", nperseg=mod.N_FFT,
                     noverlap=mod.N_FFT - mod.HOP)
    y_hat = y_hat.astype(np.float32)
    if len(y_hat) < len(audio_3s):
        y_hat = np.pad(y_hat, (0, len(audio_3s) - len(y_hat)))
    return y_hat[: len(audio_3s)]


def ukur_latensi(mod, sesi, nama_input: str, contoh_audio: np.ndarray, ulangan: int) -> dict:
    x_np, _, _, _ = _fitur(mod, contoh_audio)
    for _ in range(5):
        sesi.run(None, {nama_input: x_np})
        bersihkan(mod, sesi, contoh_audio, nama_input)

    t_onnx, t_e2e = [], []
    for _ in range(ulangan):
        t0 = time.perf_counter()
        sesi.run(None, {nama_input: x_np})
        t_onnx.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        bersihkan(mod, sesi, contoh_audio, nama_input)
        t_e2e.append((time.perf_counter() - t1) * 1000.0)

    t_onnx = np.asarray(t_onnx)
    t_e2e = np.asarray(t_e2e)
    return {
        "ulangan": ulangan,
        "onnx_median_ms": float(np.median(t_onnx)),
        "onnx_rata_ms": float(t_onnx.mean()),
        "e2e_median_ms": float(np.median(t_e2e)),
        "e2e_rata_ms": float(t_e2e.mean()),
    }


def contoh_inferensi(mod, sesi, nama_input: str, jumlah: int) -> list[dict]:
    """Contoh pada data VALIDASI (P05): campuran sintetis, ukur SI-SDR sebelum vs sesudah."""
    data = mod.muat_sesi_train_val()
    klip_bersih = data["val_bersih"]
    pool = data["val_bising_pool"]
    rng = np.random.default_rng(1015)

    baris = []
    for i, klip in enumerate(klip_bersih[:jumlah]):
        s = klip["audio"]
        L = len(s)
        snr = [-5.0, 0.0, 5.0][i % 3]
        if len(pool) <= L:
            sumber = np.tile(pool, int(np.ceil(L / len(pool))) + 1)
        else:
            sumber = pool
        mulai = int(rng.integers(0, len(sumber) - L))
        campuran, _ = mod.campur_snr(s, sumber[mulai : mulai + L], snr)
        rms = float(np.sqrt(np.mean(campuran ** 2))) + 1e-8
        campuran = (campuran / rms).astype(np.float32)
        bersih_ref = (s / rms).astype(np.float32)

        hasil = bersihkan(mod, sesi, campuran, nama_input)
        sdr_sebelum = mod.hitung_si_sdr(bersih_ref, campuran)
        sdr_sesudah = mod.hitung_si_sdr(bersih_ref, hasil)
        baris.append({
            "no": i + 1,
            "penutur": klip["partisipan"],
            "snr": snr,
            "si_sdr_sebelum": round(float(sdr_sebelum), 2),
            "si_sdr_sesudah": round(float(sdr_sesudah), 2),
            "selisih": round(float(sdr_sesudah - sdr_sebelum), 2),
        })
    return baris


def main() -> None:
    ap = argparse.ArgumentParser(description="Inferensi AE dari ONNX (kartu #26)")
    ap.add_argument("--berkas", default=str(BERKAS_ONNX))
    ap.add_argument("--latensi", type=int, default=50)
    ap.add_argument("--contoh", type=int, default=5)
    a = ap.parse_args()

    berkas = Path(a.berkas)
    if not berkas.exists():
        raise SystemExit(f"artefak tidak ada: {berkas}")

    mod = muat_modul_ae()
    sesi = muat_sesi(berkas)
    nama_input = sesi.get_inputs()[0].name

    print(f"artefak : {berkas.relative_to(AKAR)}")
    print(f"ukuran  : {berkas.stat().st_size / 1024:.2f} KB")
    print(f"masukan : {nama_input} {sesi.get_inputs()[0].shape}")
    print(f"keluaran: {sesi.get_outputs()[0].name} {sesi.get_outputs()[0].shape}")

    contoh_audio = mod.muat_sesi_train_val()["val_bersih"][0]["audio"]
    lat = ukur_latensi(mod, sesi, nama_input, contoh_audio, a.latensi)
    print(f"latensi ONNX saja : median {lat['onnx_median_ms']:.2f} ms (rata {lat['onnx_rata_ms']:.2f})")
    print(f"latensi end-to-end: median {lat['e2e_median_ms']:.2f} ms (rata {lat['e2e_rata_ms']:.2f})")
    print(f"                    ({lat['ulangan']} ulangan, 1 inti CPU, klip 3 detik)")

    if a.contoh > 0:
        print()
        print(f"{'no':>3} {'penutur':<8} {'SNR':>5} {'SI-SDR sebelum':>15} {'SI-SDR sesudah':>15} {'selisih':>8}")
        for r in contoh_inferensi(mod, sesi, nama_input, a.contoh):
            print(f"{r['no']:>3} {r['penutur']:<8} {r['snr']:>5.0f} "
                  f"{r['si_sdr_sebelum']:>15.2f} {r['si_sdr_sesudah']:>15.2f} {r['selisih']:>8.2f}")


if __name__ == "__main__":
    main()
