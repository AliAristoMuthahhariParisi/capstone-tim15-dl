"""Jalur Autoencoder (AE) — Tim 15, NIM 123450082 (Sprint 2, Task #22).

Penyempurnaan dari Sprint 1:
- Small U-Net Autoencoder 2-level (skip connections) dengan masukan 2-kanal
  (log-magnitudo + kontras lantai bising per frekuensi) untuk estimasi Ratio Mask.
- Pelatihan langsung memakai loss -SI-SDR (via torch.istft) + L1 log-magnitudo pada P01-P04.
- Evaluasi adil pada campuran validasi P05 (SNR -5 / 0 / +5 dB) identik dengan Task #23.
- Ablation Utama #1 (1 seed): A0 (tanpa geser kalimat) vs A1 (geser maju +2).
- Ablation Utama #2 (3 seed + efisiensi): W0 (Wiener alpha beku) vs W1 (AE Final + ONNX).
- Rincian per SNR (-5 / 0 / +5 dB) dan perbandingan ke batas atas fase campuran 12,4 dB.

Pemakaian:
    python models/123450082/run.py [--epochs 15]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import istft, stft

# Penambal sys.path agar src.* dapat diimpor dari root repo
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
ORACLE_CEILING_REF_DB = 12.4


# --------------------------------------------------------------------------- utilitas seed & metrik
def atur_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def hitung_si_sdr(target: np.ndarray, estimasi: np.ndarray, eps: float = 1e-8) -> float:
    t = np.asarray(target, dtype=np.float64) - np.mean(target)
    e = np.asarray(estimasi, dtype=np.float64) - np.mean(estimasi)
    skala = np.sum(e * t) / (np.sum(t ** 2) + eps)
    s_target = skala * t
    e_noise = e - s_target
    return float(10.0 * np.log10((np.sum(s_target ** 2) + eps) / (np.sum(e_noise ** 2) + eps)))


def loss_neg_si_sdr(target: torch.Tensor, estimasi: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Loss -SI-SDR terdiferensiasi penuh di domain waveform (B, L)."""
    t = target - target.mean(dim=-1, keepdim=True)
    e = estimasi - estimasi.mean(dim=-1, keepdim=True)
    skala = (e * t).sum(dim=-1, keepdim=True) / ((t ** 2).sum(dim=-1, keepdim=True) + eps)
    s_target = skala * t
    e_noise = e - s_target
    si_sdr = 10.0 * torch.log10(((s_target ** 2).sum(dim=-1) + eps) / ((e_noise ** 2).sum(dim=-1) + eps))
    return -si_sdr.mean()


def campur_snr(bersih: np.ndarray, bising: np.ndarray, snr_db: float, eps: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    p_s = float(np.mean(bersih.astype(np.float64) ** 2)) + eps
    p_n = float(np.mean(bising.astype(np.float64) ** 2)) + eps
    faktor = np.sqrt(p_s / (p_n * (10.0 ** (snr_db / 10.0))))
    bising_skala = (bising * faktor).astype(np.float32)
    campuran = (bersih + bising_skala).astype(np.float32)
    return campuran, bising_skala


def fitur_2kanal_torch(mag_256: torch.Tensor) -> torch.Tensor:
    """Bangun fitur 2-kanal (B, 2, 256, T): [log_mag ternormalisasi, kontras di atas lantai bising]."""
    m_max = mag_256.amax(dim=(1, 2), keepdim=True) + 1e-8
    lm = torch.log1p((mag_256 / m_max) * 100.0)

    # Kanal 0: log-magnitudo terstandarisasi per sampel
    ch0 = (lm - lm.mean(dim=(1, 2), keepdim=True)) / (lm.std(dim=(1, 2), keepdim=True) + 1e-6)

    # Kanal 1: kontras di atas lantai bising stasioner (persentil 15% per bin frekuensi)
    lantai = torch.quantile(lm, 0.15, dim=2, keepdim=True)
    diff = lm - lantai
    ch1 = diff / (diff.std(dim=(1, 2), keepdim=True) + 1e-6)
    return torch.stack([ch0, ch1], dim=1)


def fitur_2kanal_numpy(mag_256: np.ndarray) -> np.ndarray:
    """Versi NumPy identik untuk inferensi ONNX Runtime (1, 2, 256, T)."""
    m_max = float(np.max(mag_256)) + 1e-8
    lm = np.log1p((mag_256 / m_max) * 100.0)

    ch0 = (lm - float(np.mean(lm))) / (float(np.std(lm)) + 1e-6)
    lantai = np.percentile(lm, 15.0, axis=1, keepdims=True)
    diff = lm - lantai
    ch1 = diff / (float(np.std(diff)) + 1e-6)
    return np.stack([ch0, ch1], axis=0)[None, :, :, :].astype(np.float32)


# --------------------------------------------------------------------------- pemuat audio sesi (tanpa P06)
def muat_sesi_train_val() -> dict:
    """Muat klip bersih, klip bising berlabel, dan pool bising mesin untuk Train (P01-P04) dan Val (P05)."""
    folder_data = AKAR / "data"
    with (folder_data / "label.csv").open(encoding="utf-8-sig") as f:
        baris_label = list(csv.DictReader(f))

    daftar_audio = []
    with (folder_data / "audio_index.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            p = folder_data / "audio" / r["berkas"]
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

    def ekstrak_4s_16k(t_mulai_kejadian: float) -> np.ndarray:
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

    penutur_train = {"P01", "P02", "P03", "P04"}
    penutur_val = {"P05"}

    train_bersih, train_bising_pool = [], []
    val_bersih, val_bising_pool = [], []
    val_semua_baris = []

    for idx, r in enumerate(baris_label):
        penutur = str(r.get("partisipan", "")).strip()
        if penutur not in penutur_train and penutur not in penutur_val:
            # P06 adalah data uji — DILARANG disentuh pada Sprint 2
            continue

        kipas = float(r.get("kipas", 0) or 0)
        pompa = float(r.get("pompa", 0) or 0)
        kalimat = str(r.get("kalimat", "")).strip().lower()
        tm = float(r.get("t_mulai_host", 0))

        sig_4s = ekstrak_4s_16k(tm)
        sig_3s = pemotong.potong(sig_4s, sr=SR, durasi_target=pemotong.DURASI_EFEKTIF_DETIK).astype(np.float32)
        is_bersih = (kipas == 0.0 and pompa == 0.0)

        entri = {
            "idx_global": idx,
            "partisipan": penutur,
            "kalimat": kalimat,
            "is_bersih": is_bersih,
            "audio": sig_3s,
        }

        if penutur in penutur_train:
            if is_bersih:
                train_bersih.append(entri)
            else:
                seg_n = sig_4s[int(0.1 * SR) : int(1.0 * SR)]
                if np.sqrt(np.mean(seg_n ** 2)) > 1e-5:
                    train_bising_pool.append(seg_n)
        elif penutur in penutur_val:
            val_semua_baris.append(entri)
            if is_bersih:
                val_bersih.append(entri)
            else:
                seg_n = sig_4s[int(0.1 * SR) : int(1.0 * SR)]
                if np.sqrt(np.mean(seg_n ** 2)) > 1e-5:
                    val_bising_pool.append(seg_n)

    return {
        "train_bersih": train_bersih,
        "train_bising_pool": np.concatenate(train_bising_pool).astype(np.float32),
        "val_bersih": val_bersih,
        "val_bising_pool": np.concatenate(val_bising_pool).astype(np.float32),
        "val_semua_baris": val_semua_baris,
        "n_val": len(val_semua_baris),
    }


# --------------------------------------------------------------------------- Ablation 1 (Utama): Geser Kalimat +2
def fitur_pencocokan_ucapan(audio: np.ndarray) -> np.ndarray:
    """Vektor ciri spektral-temporal dengan pengurangan rata-rata per frekuensi (tahan bising stasioner)."""
    _, _, Z = stft(audio, fs=SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP, padded=False)
    mag = np.log1p(np.abs(Z) * 20.0)
    # Kurangi rata-rata temporal per bin frekuensi agar komponen bising mesin stasioner teredam
    mag = mag - mag.mean(axis=1, keepdims=True)
    tepi_f = np.linspace(0, mag.shape[0], 21, dtype=int)
    tepi_t = np.linspace(0, mag.shape[1], 17, dtype=int)
    grid = np.zeros((20, 16), dtype=np.float32)
    for fi in range(20):
        for ti in range(16):
            grid[fi, ti] = mag[
                tepi_f[fi] : max(tepi_f[fi] + 1, tepi_f[fi + 1]),
                tepi_t[ti] : max(tepi_t[ti] + 1, tepi_t[ti + 1]),
            ].mean()
    v = grid.ravel()
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-8)


def evaluasi_geser_kalimat(val_semua_baris: list[dict], geser: int) -> dict:
    """Evaluasi pencocokan ucapan pada P05 dengan konvensi shift(geser): label_baru[i] = label_lama[i - geser]."""
    n = len(val_semua_baris)
    pasangan = []
    for i in range(n):
        j = i - geser
        if 0 <= j < n:
            pasangan.append({
                "is_bersih": val_semua_baris[i]["is_bersih"],
                "kalimat": val_semua_baris[j]["kalimat"],
                "fitur": fitur_pencocokan_ucapan(val_semua_baris[i]["audio"]),
            })

    templat_bersih = {p["kalimat"]: p["fitur"] for p in pasangan if p["is_bersih"]}
    daftar_kelas = sorted(templat_bersih.keys())
    mat_templat = np.stack([templat_bersih[k] for k in daftar_kelas])

    benar, total, sim_sama = 0, 0, []
    for p in pasangan:
        if p["is_bersih"] or p["kalimat"] not in templat_bersih:
            continue
        skor_cos = mat_templat @ p["fitur"]
        if daftar_kelas[int(np.argmax(skor_cos))] == p["kalimat"]:
            benar += 1
        sim_sama.append(float(np.dot(templat_bersih[p["kalimat"]], p["fitur"])))
        total += 1

    return {
        "geser": geser,
        "n_pasangan": total,
        "akurasi_pencocokan": round(float(benar / total) if total > 0 else 0.0, 4),
        "rata_kosinus_sama": round(float(np.mean(sim_sama)) if sim_sama else 0.0, 4),
    }


# --------------------------------------------------------------------------- Arsitektur Small U-Net AE (2-Kanal)
class SmallUNetAE(nn.Module):
    """Small U-Net Autoencoder 2-level (2-kanal masukan) tanpa BatchNorm."""

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(16, 8, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.fuse2 = nn.Sequential(
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(8, 8, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.head_conv = nn.Conv2d(10, 1, kernel_size=3, padding=1)
        # Inisialisasi bias 0.5 (~0.62) agar gradien sigmoid responsif sejak epoch awal
        nn.init.constant_(self.head_conv.bias, 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        b = self.bottleneck(e2)
        d2 = self.fuse2(torch.cat([self.up2(b), e1], dim=1))
        d1 = self.up1(d2)
        return torch.sigmoid(self.head_conv(torch.cat([d1, x], dim=1)))


# --------------------------------------------------------------------------- Pelatihan & Evaluasi (Direct SI-SDR)
def bangun_pasangan_waveform(
    klip_bersih: list[dict], pool_bising: np.ndarray, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bangkitkan pasangan (campuran, bersih) ternormalisasi RMS pada SNR -5/0/+5 dB."""
    daftar_c, daftar_s = [], []
    for klip in klip_bersih:
        s = klip["audio"]
        L = len(s)
        for snr_db in SNR_LIST:
            if len(pool_bising) <= L:
                sumber_n = np.tile(pool_bising, int(np.ceil(L / len(pool_bising))) + 1)
            else:
                sumber_n = pool_bising
            mulai = int(rng.integers(0, len(sumber_n) - L))
            n_potong = sumber_n[mulai : mulai + L]
            campuran, _ = campur_snr(s, n_potong, snr_db)
            rms = float(np.sqrt(np.mean(campuran ** 2))) + 1e-8
            daftar_c.append((campuran / rms).astype(np.float32))
            daftar_s.append((s / rms).astype(np.float32))
    return (
        torch.tensor(np.stack(daftar_c), dtype=torch.float32),
        torch.tensor(np.stack(daftar_s), dtype=torch.float32),
    )


def proses_batch_stft_ae(model: nn.Module, y_mix: torch.Tensor, win: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward penuh: STFT -> fitur 2-kanal -> SmallUNetAE Ratio Mask -> iSTFT (fase campuran)."""
    L = y_mix.shape[-1]
    Z_c = torch.stft(y_mix, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=win, center=True, return_complex=True)
    t_asli = Z_c.shape[-1]
    t_pad = int(math.ceil(t_asli / 4) * 4)
    mag_256 = Z_c.abs()[:, :256, :]
    if t_pad > t_asli:
        mag_256 = F.pad(mag_256, (0, t_pad - t_asli), mode="replicate")

    x_in = fitur_2kanal_torch(mag_256)
    mask_256 = model(x_in)[:, 0, :, :t_asli]
    mask_257 = torch.cat([mask_256, mask_256[:, -1:, :]], dim=1)
    Z_hat = Z_c * mask_257
    y_hat = torch.istft(Z_hat, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=win, center=True, length=L)
    return y_hat, Z_hat.abs()


def latih_dan_evaluasi_seed(data: dict, seed: int, epochs: int = 15, batch_size: int = 8) -> tuple[SmallUNetAE, dict]:
    """Latih SmallUNetAE dengan loss -SI-SDR pada P01-P04, evaluasi pada Val P05 (identik Task #23)."""
    atur_seed(seed)
    rng_train = np.random.default_rng(seed * 777 + 15)
    win = torch.hann_window(N_FFT)

    model = SmallUNetAE()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    Y_mix, Y_clean = bangun_pasangan_waveform(data["train_bersih"], data["train_bising_pool"], rng_train)
    n_train = Y_mix.shape[0]

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_train)
        tot_loss, tot_si, n_batch = 0.0, 0.0, 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            ym = Y_mix[idx]
            ys = Y_clean[idx]

            optimizer.zero_grad()
            y_hat, mag_hat = proses_batch_stft_ae(model, ym, win)
            Z_s = torch.stft(ys, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=win, center=True, return_complex=True)
            l_si = loss_neg_si_sdr(ys, y_hat)
            l_mag = F.l1_loss(torch.log1p(mag_hat), torch.log1p(Z_s.abs()))
            loss = l_si + 0.5 * l_mag
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()

            tot_loss += float(loss.item())
            tot_si += float(-l_si.item())
            n_batch += 1
        scheduler.step()
        if (ep + 1) in (1, max(1, epochs // 2), epochs):
            print(f"    [Seed {seed}] Epoch {ep+1:02d}/{epochs} | Loss: {tot_loss/n_batch:+.3f} | Train SI-SDR: {tot_si/n_batch:+.2f} dB")

    # Evaluasi pada campuran Val P05 dengan RNG IDENTIK Task #23 (seed * 1000 + 15)
    model.eval()
    rng_val = np.random.default_rng(seed * 1000 + 15)
    pool_val = data["val_bising_pool"]
    per_snr: dict[str, list[float]] = {str(int(s)): [] for s in SNR_LIST}
    semua_delta: list[float] = []

    with torch.no_grad():
        for klip in data["val_bersih"]:
            s = klip["audio"]
            L = len(s)
            for snr_db in SNR_LIST:
                if len(pool_val) <= L:
                    sumber_n = np.tile(pool_val, int(np.ceil(L / len(pool_val))) + 1)
                else:
                    sumber_n = pool_val
                mulai = int(rng_val.integers(0, len(sumber_n) - L))
                n_potong = sumber_n[mulai : mulai + L]

                campuran, _ = campur_snr(s, n_potong, snr_db)
                si_in = hitung_si_sdr(s, campuran)

                rms = float(np.sqrt(np.mean(campuran ** 2))) + 1e-8
                ym_t = torch.tensor((campuran / rms)[None, :], dtype=torch.float32)
                y_hat_t, _ = proses_batch_stft_ae(model, ym_t, win)
                estimasi = y_hat_t[0].numpy() * rms

                si_out = hitung_si_sdr(s, estimasi)
                delta = si_out - si_in
                per_snr[str(int(snr_db))].append(delta)
                semua_delta.append(delta)

    metrik_seed = {
        "delta_si_sdr": round(float(np.mean(semua_delta)), 4),
        "snr_-5": round(float(np.mean(per_snr["-5"])), 4),
        "snr_0": round(float(np.mean(per_snr["0"])), 4),
        "snr_5": round(float(np.mean(per_snr["5"])), 4),
    }
    return model, metrik_seed


# --------------------------------------------------------------------------- Ekspor ONNX & Benchmark 3 detik
def ekspor_dan_ukur_onnx(model: nn.Module, contoh_audio_3s: np.ndarray, onnx_path: Path, n_runs: int = 50) -> dict:
    model.eval().cpu()
    win = torch.hann_window(N_FFT)
    y_t = torch.tensor(contoh_audio_3s[None, :], dtype=torch.float32)
    Z_c = torch.stft(y_t, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=win, center=True, return_complex=True)
    t_asli = Z_c.shape[-1]
    t_pad = int(math.ceil(t_asli / 4) * 4)
    mag_256 = Z_c.abs()[:, :256, :]
    if t_pad > t_asli:
        mag_256 = F.pad(mag_256, (0, t_pad - t_asli), mode="replicate")
    dummy = fitur_2kanal_torch(mag_256)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["fitur_spektrogram"],
        output_names=["ratio_mask"],
        dynamic_axes={
            "fitur_spektrogram": {0: "batch_size", 3: "time_frames"},
            "ratio_mask": {0: "batch_size", 3: "time_frames"},
        },
    )
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)

    ukuran_kb = os.path.getsize(onnx_path) / 1024.0
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    def infer_e2e_3s(audio_3s: np.ndarray) -> np.ndarray:
        # padded=False menyamakan jumlah frame SciPy (188) dengan torch.stft(center=True)
        _, _, Z = stft(audio_3s, fs=SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP, padded=False)
        mag = np.abs(Z).astype(np.float32)
        ta = mag.shape[1]
        tp = int(math.ceil(ta / 4) * 4)
        m256 = mag[:256, :]
        if tp > ta:
            m256 = np.pad(m256, ((0, 0), (0, tp - ta)), mode="edge")
        x_np = fitur_2kanal_numpy(m256)
        mask_256 = sess.run(None, {inp_name: x_np})[0][0, 0, :, :ta]
        mask_penuh = np.zeros_like(mag, dtype=np.float32)
        mask_penuh[:256, :] = np.clip(mask_256, 0.0, 1.0)
        mask_penuh[256, :] = mask_penuh[255, :]
        _, y_hat = istft(mask_penuh * Z, fs=SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
        return y_hat[: len(audio_3s)].astype(np.float32)

    x_np_only = dummy.numpy().astype(np.float32)
    for _ in range(5):
        _ = sess.run(None, {inp_name: x_np_only})
        _ = infer_e2e_3s(contoh_audio_3s)

    t_ort, t_e2e = [], []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {inp_name: x_np_only})
        t_ort.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        _ = infer_e2e_3s(contoh_audio_3s)
        t_e2e.append((time.perf_counter() - t1) * 1000.0)

    n_param = sum(p.numel() for p in model.parameters())
    return {
        "onnx_path": str(onnx_path.relative_to(AKAR)).replace("\\", "/"),
        "jumlah_parameter": int(n_param),
        "ukuran_onnx_kb": round(float(ukuran_kb), 2),
        "latensi_onnx_3s_ms": round(float(np.mean(t_ort)), 2),
        "latensi_onnx_3s_ms_sb": round(float(np.std(t_ort)), 2),
        "latensi_e2e_3s_ms": round(float(np.mean(t_e2e)), 2),
        "latensi_e2e_3s_ms_sb": round(float(np.std(t_e2e)), 2),
    }


def muat_hasil_wiener_w0() -> dict | None:
    p = AKAR / "results" / "baseline" / "metrics.json"
    if not p.exists():
        return None
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint 2 Task #22 — Jalur AE (NIM 123450082)")
    parser.add_argument("--epochs", type=int, default=15, help="Jumlah epoch pelatihan AE per seed")
    parser.add_argument("--final", action="store_true", help="DILARANG pada Sprint 2 (evaluasi uji P06)")
    args = parser.parse_args()

    if args.final:
        raise RuntimeError("Aturan Sprint 2: Jangan menjalankan --final (data uji P06) di Sprint 2!")

    t_mulai = time.time()
    print("=== TASK #22: JALUR AUTOENCODER (SMALL U-NET 2-KANAL DIRECT SI-SDR) — SPRINT 2 ===")
    data = muat_sesi_train_val()
    print(
        f"Data dimuat | Train (P01-P04): {len(data['train_bersih'])} klip bersih, pool bising {len(data['train_bising_pool'])/SR:.1f} dtk"
        f" | Val (P05): {data['n_val']} baris ({len(data['val_bersih'])} bersih, pool bising {len(data['val_bising_pool'])/SR:.1f} dtk)"
    )

    # ------------------------------------------------------------------ 1. ABLATION 1 (UTAMA): GESER +2
    print("\n--- 1. Ablation Utama #1 (1 Seed): Sebelum vs Sesudah Koreksi Label Kalimat (+2) ---")
    ab_a0 = evaluasi_geser_kalimat(data["val_semua_baris"], geser=0)
    ab_a1 = evaluasi_geser_kalimat(data["val_semua_baris"], geser=2)
    print(f"  [A0] Tanpa geser (shift= 0) : Akurasi Pencocokan = {ab_a0['akurasi_pencocokan']*100:5.1f}% | Kosinus sama = {ab_a0['rata_kosinus_sama']:.4f} (n={ab_a0['n_pasangan']})")
    print(f"  [A1] Geser +2    (shift=+2) : Akurasi Pencocokan = {ab_a1['akurasi_pencocokan']*100:5.1f}% | Kosinus sama = {ab_a1['rata_kosinus_sama']:.4f} (n={ab_a1['n_pasangan']})")

    # ------------------------------------------------------------------ 2. KONFIGURASI AKHIR AE (3 SEED)
    print(f"\n--- 2. Pelatihan & Evaluasi AE Final pada 3 Seed ({SEEDS_FINAL}), {args.epochs} Epoch ---")
    per_seed = {}
    model_terbaik = None
    skor_terbaik = -1e9
    seed_terbaik = 1

    for s in SEEDS_FINAL:
        model_s, met_s = latih_dan_evaluasi_seed(data, seed=s, epochs=args.epochs)
        per_seed[str(s)] = met_s
        print(
            f"  ==> Seed {s} Val P05 | ΔSI-SDR: {met_s['delta_si_sdr']:+6.3f} dB | "
            f"-5dB: {met_s['snr_-5']:+6.3f} | 0dB: {met_s['snr_0']:+6.3f} | +5dB: {met_s['snr_5']:+6.3f}"
        )
        if met_s["delta_si_sdr"] > skor_terbaik:
            skor_terbaik = met_s["delta_si_sdr"]
            model_terbaik = model_s
            seed_terbaik = s

    def ringkas(k: str) -> tuple[float, float]:
        vals = [per_seed[str(s)][k] for s in SEEDS_FINAL]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    m_tot, s_tot = ringkas("delta_si_sdr")
    m_m5, s_m5 = ringkas("snr_-5")
    m_0, s_0 = ringkas("snr_0")
    m_p5, s_p5 = ringkas("snr_5")

    print("\nRingkasan AE Final — 3 Seed (rerata ± sb):")
    print(f"  ΔSI-SDR Total : {m_tot:+.4f} ± {s_tot:.4f} dB  (jarak ke batas atas 12.4 dB: {ORACLE_CEILING_REF_DB - m_tot:.2f} dB)")
    print(f"  SNR -5 dB     : {m_m5:+.4f} ± {s_m5:.4f} dB")
    print(f"  SNR  0 dB     : {m_0:+.4f} ± {s_0:.4f} dB")
    print(f"  SNR +5 dB     : {m_p5:+.4f} ± {s_p5:.4f} dB")

    # ------------------------------------------------------------------ 3. EKSPOR ONNX & BENCHMARK (W1)
    print(f"\n--- 3. Ekspor ONNX (dari seed terbaik={seed_terbaik}) & Benchmark CPU 3 Detik ---")
    onnx_path = AKAR / "models" / "123450082" / "ae_final.onnx"
    efisiensi = ekspor_dan_ukur_onnx(model_terbaik, data["val_bersih"][0]["audio"], onnx_path)
    print(f"  File ONNX       : {efisiensi['onnx_path']} ({efisiensi['ukuran_onnx_kb']:.2f} KB, {efisiensi['jumlah_parameter']:,} param)")
    print(f"  Latensi ONNX 3s : {efisiensi['latensi_onnx_3s_ms']:.2f} ± {efisiensi['latensi_onnx_3s_ms_sb']:.2f} ms (inferensi murni)")
    print(f"  Latensi E2E  3s : {efisiensi['latensi_e2e_3s_ms']:.2f} ± {efisiensi['latensi_e2e_3s_ms_sb']:.2f} ms (STFT + ONNX + iSTFT)")

    # ------------------------------------------------------------------ 4. KOMPARASI W0 (WIENER) vs W1 (AE)
    w0 = muat_hasil_wiener_w0()
    print("\n--- 4. Ablation Utama #2: Wiener (W0) vs AE Final (W1) ---")
    if w0 and "metrik" in w0 and "efisiensi" in w0:
        w0_m = w0["metrik"]["si_sdr_peningkatan"]
        w0_s = w0["metrik"].get("si_sdr_peningkatan_sb", 0.0)
        w0_kb = w0["efisiensi"]["ukuran_kb"]
        w0_ms = w0["efisiensi"]["latensi_3s_ms"]
        print(f"  [W0] Wiener (alpha beku) : {w0_m:+.4f} ± {w0_s:.4f} dB | {w0_kb:6.2f} KB | {w0_ms:6.2f} ms (3s E2E)")
        print(f"  [W1] AE Final (ONNX)     : {m_tot:+.4f} ± {s_tot:.4f} dB | {efisiensi['ukuran_onnx_kb']:6.2f} KB | {efisiensi['latensi_e2e_3s_ms']:6.2f} ms (3s E2E)")
        print(f"  Selisih W1 - W0          : {m_tot - w0_m:+.4f} dB")
    else:
        print("  (Info: gunakan W0 dari Task #23 = -0.2854 ± 0.0609 dB | 0.16 KB | 3.13 ms di catatan.md)")

    # ------------------------------------------------------------------ 5. SIMPAN RESULTS/123450082/METRICS.JSON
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
        "batas_atas_fase_campuran_db": ORACLE_CEILING_REF_DB,
        "ablation": {
            "A0_tanpa_geser": ab_a0,
            "A1_geser_plus2": ab_a1,
        },
        "efisiensi": efisiensi,
        "data_hash": data_hash_val,
        "perangkat": "cpu laptop",
        "model": "ae",
        "arsitektur": "SmallUNetAE_2ChContrast_DirectSISDR",
        "epochs": args.epochs,
        "split": "val_P05",
        "n_val": int(data["n_val"]),
        "n_test": 0,
        "durasi_detik": round(durasi, 1),
    }

    out_path = AKAR / "results" / "123450082" / "metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(hasil_json, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"\n[OK] Tersimpan di {out_path}")
    print(f"[OK] data_hash = {data_hash_val} | durasi = {durasi:.1f} detik")


if __name__ == "__main__":
    main()