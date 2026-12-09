"""Pembanding Non-DL (Wiener Filter) — Tim 15, NIM 123450082 (Sprint 2, Task #23).

Protokol Sprint 2:
- Menggunakan data validasi P05 (sesi asli Sprint 1 apa adanya; TIDAK menyentuh P06/uji).
- Ablation non-DL pada seed=1 untuk memilih dan membekukan parameter alpha dari val.
- Evaluasi konfigurasi akhir (alpha beku) pada seed = 1, 2, 3 dengan rincian SNR -5 / 0 / +5 dB.
- Mengukur ukuran artefak (KB) dan latensi inferensi 3 detik audio (ms) di CPU.
- Menyimpan results/baseline/metrics.json dengan skema valid (metrik, seed, data_hash).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
from scipy.signal import istft, stft
from scipy.ndimage import uniform_filter1d

# Penambal sys.path agar src.* dapat diimpor saat dijalankan dari root repo
AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common import manifest, split
from src.protokol import pemotong

SR = 16000
N_FFT = 512
HOP = 256
SNR_LIST = [-5.0, 0.0, 5.0]
SEEDS_FINAL = [1, 2, 3]


# --------------------------------------------------------------------------- metrik
def hitung_si_sdr(target: np.ndarray, estimasi: np.ndarray, eps: float = 1e-8) -> float:
    """Menghitung SI-SDR (dB) antara target bersih dan estimasi."""
    t = np.asarray(target, dtype=np.float64) - np.mean(target)
    e = np.asarray(estimasi, dtype=np.float64) - np.mean(estimasi)
    skala = np.sum(e * t) / (np.sum(t ** 2) + eps)
    s_target = skala * t
    e_noise = e - s_target
    return float(10.0 * np.log10((np.sum(s_target ** 2) + eps) / (np.sum(e_noise ** 2) + eps)))


# --------------------------------------------------------------------------- pemuat audio P05 (val)
def muat_klip_val_p05() -> tuple[list[dict], np.ndarray, int]:
    """Muat klip ucapan bersih dan kumpulan bising mesin asli dari penutur validasi P05."""
    folder_data = AKAR / "data"
    label_path = folder_data / "label.csv"
    index_path = folder_data / "audio_index.csv"
    audio_dir = folder_data / "audio"

    with label_path.open(encoding="utf-8-sig") as f:
        baris_label = list(csv.DictReader(f))

    daftar_audio = []
    with index_path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            p = audio_dir / r["berkas"]
            with wave.open(str(p), "rb") as w:
                n_frames = int(r["jumlah_sampel"])
                raw = w.readframes(n_frames)
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if w.getnchannels() > 1:
                    pcm = pcm.reshape(-1, w.getnchannels()).mean(axis=1)
            sr_file = int(r["sample_rate"])
            t_mulai = float(r["t_mulai_host"])
            daftar_audio.append({
                "t_mulai": t_mulai,
                "t_selesai": t_mulai + n_frames / sr_file,
                "sr": sr_file,
                "n": n_frames,
                "data": pcm,
            })

    def ekstrak_4detik_16k(t_mulai_kejadian: float) -> np.ndarray:
        durasi = 4.0
        ta = t_mulai_kejadian + durasi
        potongan = []
        sr_asal = 48000
        for a in daftar_audio:
            if a["t_selesai"] <= t_mulai_kejadian or a["t_mulai"] >= ta:
                continue
            sr_asal = a["sr"]
            i0 = max(0, int(round((t_mulai_kejadian - a["t_mulai"]) * a["sr"])))
            i1 = min(a["n"], int(round((ta - a["t_mulai"]) * a["sr"])))
            potongan.append(a["data"][i0:i1])

        if not potongan:
            return np.zeros(int(durasi * SR), dtype=np.float32)

        sig = np.concatenate(potongan)
        if sr_asal == 48000:
            sig = sig[::3]
        target_len = int(durasi * SR)
        if len(sig) < target_len:
            sig = np.pad(sig, (0, target_len - len(sig)))
        return sig[:target_len].astype(np.float32)

    baris_p05 = [r for r in baris_label if str(r.get("partisipan", "")).strip() == "P05"]
    n_val_total = len(baris_p05)

    klip_bersih = []
    potongan_bising = []

    for idx, r in enumerate(baris_p05):
        kipas = float(r.get("kipas", 0) or 0)
        pompa = float(r.get("pompa", 0) or 0)
        tm = float(r.get("t_mulai_host", 0))
        sig_4s = ekstrak_4detik_16k(tm)

        if kipas == 0.0 and pompa == 0.0:
            # Ambil jendela 3 detik efektif (buang 1 detik pertama sesuai protokol)
            sig_3s = pemotong.potong(sig_4s, sr=SR, durasi_target=pemotong.DURASI_EFEKTIF_DETIK)
            klip_bersih.append({
                "id": idx,
                "kalimat": str(r.get("kalimat", "")).strip().lower(),
                "audio": sig_3s.astype(np.float32),
            })
        else:
            # Ambil 1 detik awal sebelum ucapan (bising mesin murni kipas/pompa)
            segmen_awal = sig_4s[int(0.1 * SR) : int(1.0 * SR)]
            if np.sqrt(np.mean(segmen_awal ** 2)) > 1e-5:
                potongan_bising.append(segmen_awal)

    if not klip_bersih:
        raise RuntimeError("Tidak ditemukan rekaman bersih (kipas=0, pompa=0) pada penutur P05.")
    if not potongan_bising:
        raise RuntimeError("Tidak ditemukan segmen bising mesin pada penutur P05.")

    pool_bising = np.concatenate(potongan_bising).astype(np.float32)
    return klip_bersih, pool_bising, n_val_total


def campur_snr(bersih: np.ndarray, bising: np.ndarray, snr_db: float, eps: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Campur sinyal bersih dan bising pada SNR target (dB)."""
    p_s = float(np.mean(bersih.astype(np.float64) ** 2)) + eps
    p_n = float(np.mean(bising.astype(np.float64) ** 2)) + eps
    faktor = np.sqrt(p_s / (p_n * (10.0 ** (snr_db / 10.0))))
    bising_skala = (bising * faktor).astype(np.float32)
    campuran = (bersih + bising_skala).astype(np.float32)
    return campuran, bising_skala


# --------------------------------------------------------------------------- Wiener Filter & Oracle
def wiener_denoise(
    sinyal: np.ndarray,
    alpha: float = 1.0,
    beta: float = 0.05,
    metode_noise: str = "energi_rendah",
    smooth_frames: int = 3,
    eps: float = 1e-10,
) -> np.ndarray:
    """Wiener Filter domain STFT (parametric) dengan estimasi noise adaptif & smoothing temporal."""
    _, _, Zxx = stft(sinyal, fs=SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    power_x = np.abs(Zxx) ** 2

    if metode_noise == "frame_awal":
        # Varian N0: default tanpa smoothing, estimasi noise dari 6 frame pertama
        n_awal = max(1, min(6, power_x.shape[1]))
        power_n = np.mean(power_x[:, :n_awal], axis=1, keepdims=True)
        gain = np.clip((power_x - alpha * power_n) / (power_x + eps), beta, 1.0)
    else:
        # Varian N1: estimasi PSD noise dari 15% frame berenergi terendah (segmen hening bising mesin)
        energi_frame = np.sum(power_x, axis=0)
        k_hening = max(4, int(round(0.15 * len(energi_frame))))
        idx_hening = np.argsort(energi_frame)[:k_hening]
        power_n = np.mean(power_x[:, idx_hening], axis=1, keepdims=True)

        # Smoothing temporal ringan untuk meredam musical noise
        power_x_smooth = uniform_filter1d(power_x, size=smooth_frames, axis=1)

        # Parametric Wiener Gain: P_speech / (P_speech + alpha * P_noise)
        power_s = np.maximum(power_x_smooth - power_n, 0.0)
        gain = np.clip(power_s / (power_s + alpha * power_n + eps), beta, 1.0)

    Z_hat = gain * Zxx
    _, y_hat = istft(Z_hat, fs=SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    return y_hat[: len(sinyal)].astype(np.float32)


def oracle_mask_fase_campuran(bersih: np.ndarray, bising_skala: np.ndarray, campuran: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Batas atas teoretis (Ideal Ratio Mask + fase campuran)."""
    _, _, S = stft(bersih, fs=SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    _, _, N = stft(bising_skala, fs=SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    _, _, X = stft(campuran, fs=SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    irm = np.abs(S) / (np.abs(S) + np.abs(N) + eps)
    _, y_oracle = istft(irm * X, fs=SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    return y_oracle[: len(bersih)].astype(np.float32)


# --------------------------------------------------------------------------- evaluasi
def evaluasi_satu_seed(
    klip_bersih: list[dict],
    pool_bising: np.ndarray,
    seed: int,
    alpha: float,
    beta: float = 0.05,
    metode_noise: str = "persentil",
    hitung_oracle: bool = False,
) -> dict:
    """Evaluasi Wiener pada 1 seed untuk seluruh klip P05 across SNR -5, 0, +5 dB."""
    rng = np.random.default_rng(seed * 1000 + 15)
    per_snr: dict[str, list[float]] = {str(int(s)): [] for s in SNR_LIST}
    oracle_deltas: list[float] = []
    semua_delta: list[float] = []

    for klip in klip_bersih:
        s = klip["audio"]
        L = len(s)
        for snr_db in SNR_LIST:
            # Potong bising sepanjang L secara acak terkendali oleh seed
            if len(pool_bising) <= L:
                ulang = int(np.ceil(L / len(pool_bising))) + 1
                sumber_n = np.tile(pool_bising, ulang)
            else:
                sumber_n = pool_bising
            mulai = int(rng.integers(0, len(sumber_n) - L))
            n_potong = sumber_n[mulai : mulai + L]

            campuran, n_skala = campur_snr(s, n_potong, snr_db)
            si_in = hitung_si_sdr(s, campuran)

            estimasi = wiener_denoise(campuran, alpha=alpha, beta=beta, metode_noise=metode_noise)
            si_out = hitung_si_sdr(s, estimasi)
            delta = si_out - si_in

            per_snr[str(int(snr_db))].append(delta)
            semua_delta.append(delta)

            if hitung_oracle:
                y_or = oracle_mask_fase_campuran(s, n_skala, campuran)
                oracle_deltas.append(hitung_si_sdr(s, y_or) - si_in)

    hasil = {
        "seed": seed,
        "delta_si_sdr": float(np.mean(semua_delta)),
        "snr_-5": float(np.mean(per_snr["-5"])),
        "snr_0": float(np.mean(per_snr["0"])),
        "snr_5": float(np.mean(per_snr["5"])),
    }
    if hitung_oracle:
        hasil["oracle_delta_si_sdr"] = float(np.mean(oracle_deltas))
    return hasil


def ukur_latensi_3detik(contoh_audio: np.ndarray, alpha: float, beta: float, metode_noise: str, n_runs: int = 100) -> tuple[float, float]:
    """Ukur latensi inferensi CPU untuk 1 klip audio 3 detik (ms)."""
    for _ in range(10):
        _ = wiener_denoise(contoh_audio, alpha=alpha, beta=beta, metode_noise=metode_noise)

    waktu_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = wiener_denoise(contoh_audio, alpha=alpha, beta=beta, metode_noise=metode_noise)
        waktu_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(waktu_ms)), float(np.std(waktu_ms))


def main() -> None:
    t_mulai = time.time()
    print("=== TASK #23: PEMBANDING NON-DL (WIENER FILTER) — VALIDASI P05 ===")

    klip_bersih, pool_bising, n_val_total = muat_klip_val_p05()
    print(f"Data validasi P05 : {n_val_total} baris total | {len(klip_bersih)} klip bersih (3 dtk) | pool bising {len(pool_bising)/SR:.1f} dtk")

    # ------------------------------------------------------------------ 1. ABLATION (1 SEED)
    print("\n--- 1. Ablation Non-DL pada Val P05 (seed = 1) ---")
    kandidat_ablation = [
        {"kode": "N0",  "nama": "Wiener default (alpha=1.0, frame_awal)",  "alpha": 1.0,  "beta": 0.05, "metode_noise": "frame_awal"},
        {"kode": "N1a", "nama": "Parametric Wiener (alpha=0.25)",          "alpha": 0.25, "beta": 0.05, "metode_noise": "energi_rendah"},
        {"kode": "N1b", "nama": "Parametric Wiener (alpha=0.50)",          "alpha": 0.50, "beta": 0.05, "metode_noise": "energi_rendah"},
        {"kode": "N1c", "nama": "Parametric Wiener (alpha=1.00)",          "alpha": 1.00, "beta": 0.05, "metode_noise": "energi_rendah"},
        {"kode": "N1d", "nama": "Parametric Wiener (alpha=1.50)",          "alpha": 1.50, "beta": 0.05, "metode_noise": "energi_rendah"},
        {"kode": "N1e", "nama": "Parametric Wiener (alpha=2.00)",          "alpha": 2.00, "beta": 0.05, "metode_noise": "energi_rendah"},
    ]

    hasil_ablation = []
    for k in kandidat_ablation:
        res = evaluasi_satu_seed(
            klip_bersih, pool_bising, seed=1,
            alpha=k["alpha"], beta=k["beta"], metode_noise=k["metode_noise"],
            hitung_oracle=(k["kode"] == "N0"),
        )
        entri = {**k, **res}
        hasil_ablation.append(entri)
        print(
            f"  [{k['kode']}] {k['nama']:<40} | "
            f"ΔSI-SDR: {res['delta_si_sdr']:+6.3f} dB | "
            f"-5dB: {res['snr_-5']:+6.3f} | 0dB: {res['snr_0']:+6.3f} | +5dB: {res['snr_5']:+6.3f}"
        )
        if "oracle_delta_si_sdr" in res:
            print(f"        (Info Batas Atas Oracle Mask + Fase Campuran: {res['oracle_delta_si_sdr']:+.3f} dB)")

    # Pilih pemenang dari validasi dan BEKUKAN alpha (tidak di-retune di data uji)
    pemenang = max(hasil_ablation, key=lambda x: x["delta_si_sdr"])
    alpha_beku = pemenang["alpha"]
    beta_beku = pemenang["beta"]
    metode_beku = pemenang["metode_noise"]
    print(f"\n>>> Konfigurasi dibekukan dari val: [{pemenang['kode']}] alpha={alpha_beku}, beta={beta_beku}, noise={metode_beku}")

    # ------------------------------------------------------------------ 2. KONFIGURASI AKHIR (3 SEED)
    print("\n--- 2. Evaluasi Konfigurasi Akhir (alpha beku) pada Seed 1, 2, 3 ---")
    per_seed = {}
    for s in SEEDS_FINAL:
        res_s = evaluasi_satu_seed(
            klip_bersih, pool_bising, seed=s,
            alpha=alpha_beku, beta=beta_beku, metode_noise=metode_beku,
        )
        per_seed[str(s)] = {
            "delta_si_sdr": round(res_s["delta_si_sdr"], 4),
            "snr_-5": round(res_s["snr_-5"], 4),
            "snr_0": round(res_s["snr_0"], 4),
            "snr_5": round(res_s["snr_5"], 4),
        }
        print(
            f"  Seed {s} | ΔSI-SDR: {res_s['delta_si_sdr']:+6.3f} dB | "
            f"-5dB: {res_s['snr_-5']:+6.3f} | 0dB: {res_s['snr_0']:+6.3f} | +5dB: {res_s['snr_5']:+6.3f}"
        )

    def ringkas(kunci: str) -> tuple[float, float]:
        vals = [per_seed[str(s)][kunci] for s in SEEDS_FINAL]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    m_tot, s_tot = ringkas("delta_si_sdr")
    m_m5, s_m5 = ringkas("snr_-5")
    m_0, s_0 = ringkas("snr_0")
    m_p5, s_p5 = ringkas("snr_5")

    print(f"\nRingkasan 3 Seed (rerata ± sb):")
    print(f"  ΔSI-SDR Total : {m_tot:+.4f} ± {s_tot:.4f} dB")
    print(f"  SNR -5 dB     : {m_m5:+.4f} ± {s_m5:.4f} dB")
    print(f"  SNR  0 dB     : {m_0:+.4f} ± {s_0:.4f} dB")
    print(f"  SNR +5 dB     : {m_p5:+.4f} ± {s_p5:.4f} dB")

    # ------------------------------------------------------------------ 3. UKURAN (KB) & LATENSI 3 DETIK (MS)
    out_dir = AKAR / "results" / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    artefak_path = out_dir / "wiener_config.json"
    with artefak_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "metode": "wiener_stft",
                "alpha_beku": alpha_beku,
                "beta_beku": beta_beku,
                "metode_noise": metode_beku,
                "n_fft": N_FFT,
                "hop": HOP,
                "sr": SR,
            },
            f,
            indent=2,
        )
    ukuran_kb = os.path.getsize(artefak_path) / 1024.0
    lat_mean_ms, lat_std_ms = ukur_latensi_3detik(klip_bersih[0]["audio"], alpha_beku, beta_beku, metode_beku)
    print(f"\nEfisiensi CPU (W0):")
    print(f"  Ukuran artefak : {ukuran_kb:.2f} KB")
    print(f"  Latensi 3 dtk  : {lat_mean_ms:.2f} ± {lat_std_ms:.2f} ms")

    # ------------------------------------------------------------------ 4. SIMPAN RESULTS/BASELINE/METRICS.JSON
    durasi = time.time() - t_mulai
    data_hash_val = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())

    hasil_json = {
        "metrik": {
            "si_sdr_peningkatan": round(m_tot, 4),
            "si_sdr_peningkatan_sb": round(s_tot, 4),
            "si_sdr_snr_-5": round(m_m5, 4),
            "si_sdr_snr_-5_sb": round(s_m5, 4),
            "si_sdr_snr_0": round(m_0, 4),
            "si_sdr_snr_0_sb": round(s_0, 4),
            "si_sdr_snr_5": round(m_p5, 4),
            "si_sdr_snr_5_sb": round(s_p5, 4),
            "akurasi_perintah": 0.0,
        },
        "seed": 1,
        "seeds": SEEDS_FINAL,
        "per_seed": per_seed,
        "ablation_val_seed1": [
            {
                "kode": a["kode"],
                "nama": a["nama"],
                "alpha": a["alpha"],
                "metode_noise": a["metode_noise"],
                "delta_si_sdr": round(a["delta_si_sdr"], 4),
                "snr_-5": round(a["snr_-5"], 4),
                "snr_0": round(a["snr_0"], 4),
                "snr_5": round(a["snr_5"], 4),
            }
            for a in hasil_ablation
        ],
        "parameter_beku": {
            "alpha": alpha_beku,
            "beta": beta_beku,
            "metode_noise": metode_beku,
        },
        "efisiensi": {
            "ukuran_kb": round(ukuran_kb, 3),
            "latensi_3s_ms": round(lat_mean_ms, 3),
            "latensi_3s_ms_sb": round(lat_std_ms, 3),
        },
        "data_hash": data_hash_val,
        "perangkat": "cpu laptop",
        "model": "wiener_baseline",
        "split": "val_P05",
        "n_val": n_val_total,
        "n_test": 0,
        "durasi_detik": round(durasi, 1),
    }

    metrics_path = out_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(hasil_json, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"\n[OK] Tersimpan di {metrics_path}")
    print(f"[OK] data_hash = {data_hash_val}")


if __name__ == "__main__":
    main()