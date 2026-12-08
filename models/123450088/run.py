"""Model jalur RNN — Tim 15, NIM 123450088.

Arsitektur:
    Jaringan berulang (LSTM/GRU) atas urutan 32 frame spektrogram, dengan kepala
    penaksir masker per frame (time-frequency mask) dan klasifikasi 10 perintah.

Pemakaian:
    python models/123450088/run.py --seed 1 [--epochs 60] [--final]
    # variasi untuk ablation / tuning (Sprint 2):
    python models/123450088/run.py --seed 1 --sel gru --hidden 32 --tag ablasi_gru32
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "rnn"


def bangun_rnn(
    n_kelas: int,
    hidden: int = 64,
    layers: int = 1,
    bidir: bool = False,
    pakai_masker: bool = True,
    dropout: float = 0.2,
    sel: str = "lstm",
):
    """Bangun model berulang sesuai konfigurasi (dipakai juga untuk ablation)."""
    import torch.nn as nn

    kelas = {"lstm": nn.LSTM, "gru": nn.GRU}[sel]
    arah = 2 if bidir else 1

    class RNNMaskerSpektrogram(nn.Module):
        def __init__(self, jumlah_kelas: int) -> None:
            super().__init__()
            self.rnn = kelas(
                input_size=40,
                hidden_size=hidden,
                num_layers=layers,
                batch_first=True,
                bidirectional=bidir,
                dropout=(dropout if layers > 1 else 0.0),
            )
            self.pakai_masker = pakai_masker
            if pakai_masker:
                self.masker = nn.Sequential(nn.Linear(hidden * arah, 1), nn.Sigmoid())
            self.kepala = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(hidden * arah, jumlah_kelas),
            )

        def forward(self, x):
            urut, _ = self.rnn(x)                     # [B, frame, hidden*arah]
            if self.pakai_masker:
                urut = urut * self.masker(urut)       # masker per frame
            return self.kepala(urut.mean(dim=1))

    return RNNMaskerSpektrogram(n_kelas)


def latih_dan_prediksi(
    seed: int,
    final: bool,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    wd: float = 1e-4,
    hidden: int = 64,
    layers: int = 1,
    bidir: bool = False,
    pakai_masker: bool = True,
    dropout: float = 0.2,
    sel: str = "lstm",
):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    sumber = data.sumber_data()
    assert Xtr.ndim == 3, f"Masukan spektrogram harus 3D [N, frame, bin], ditemukan {Xtr.shape}"
    n_kelas = len(data.KALIMAT)

    Xtr_t = torch.tensor(np.asarray(Xtr, dtype=np.float32))
    ytr_t = torch.tensor(np.asarray(ytr, dtype=np.int64), dtype=torch.long)
    Xva_t = torch.tensor(np.asarray(Xva, dtype=np.float32))

    model = bangun_rnn(
        n_kelas,
        hidden=hidden,
        layers=layers,
        bidir=bidir,
        pakai_masker=pakai_masker,
        dropout=dropout,
        sel=sel,
    )
    n_param = sum(p.numel() for p in model.parameters())
    print(f"sumber data : {sumber}")
    print(f"masukan     : latih {tuple(Xtr_t.shape)}, validasi {tuple(Xva_t.shape)}")
    print(
        f"model       : {sel.upper()} hidden={hidden} layers={layers} bidir={bidir} "
        f"masker={pakai_masker} dropout={dropout} ({n_param:,} parameter, {n_kelas} kelas)"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    rugi_fn = nn.CrossEntropyLoss()

    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        model.train()
        urutan = rng.permutation(len(Xtr_t))
        total = 0.0
        for i in range(0, len(urutan), batch_size):
            idx = urutan[i : i + batch_size]
            opt.zero_grad()
            keluar = model(Xtr_t[idx])
            rugi = rugi_fn(keluar, ytr_t[idx])
            rugi.backward()
            opt.step()
            total += float(rugi.item()) * len(idx)

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                pred_ep = model(Xva_t).argmax(dim=1).numpy()
            print(f"  epoch {ep:2d}/{epochs}  loss={total/len(Xtr_t):.4f}  val_acc={(pred_ep == yva).mean():.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(Xva_t)
        assert logits.shape == (len(Xva), n_kelas), f"Bentuk keluaran tidak sesuai: {logits.shape}"
        pred_val = logits.argmax(dim=1).numpy().astype(np.int64)
        pred_test = (
            model(torch.tensor(np.asarray(Xte, dtype=np.float32))).argmax(dim=1).numpy().astype(np.int64)
            if final and Xte is not None
            else None
        )
    return pred_val, pred_test, sumber


def main() -> None:
    ap = argparse.ArgumentParser(description="Model jalur RNN Tim 15")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    # --- konfigurasi untuk tuning/ablation (Sprint 2) ---
    ap.add_argument("--sel", choices=["lstm", "gru"], default="lstm")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--bidir", action="store_true")
    ap.add_argument("--tanpa-masker", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--tag", default="", help="akhiran nama berkas hasil, mis. ablasi_gru32")
    a = ap.parse_args()

    t0 = time.time()
    pred_val, pred_test, sumber = latih_dan_prediksi(
        a.seed,
        a.final,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        wd=a.wd,
        hidden=a.hidden,
        layers=a.layers,
        bidir=a.bidir,
        pakai_masker=not a.tanpa_masker,
        dropout=a.dropout,
        sel=a.sel,
    )
    durasi = time.time() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    akhiran = f"_{a.tag}" if a.tag else ""

    # Artefak resmi tetap di results/<nim>/. Hasil eksperimen (tuning/ablation)
    # masuk ke results/<nim>/eksperimen/ supaya tidak menumpuk di folder resmi.
    if akhiran:
        out_eks = out / "eksperimen"
        out_eks.mkdir(parents=True, exist_ok=True)
        berkas_pred = out_eks / f"pred_val{akhiran}.npy"
    else:
        out_eks = out
        berkas_pred = out / "pred_val.npy"
    np.save(berkas_pred, np.asarray(pred_val))

    perintah = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim",
        NIM,
        "--model",
        JALUR,
        "--seed",
        str(a.seed),
        "--pred-val",
        str(berkas_pred),
        "--durasi",
        f"{durasi:.1f}",
        "--perangkat",
        a.perangkat,
    ]
    if pred_test is not None:
        np.save(out_eks / f"pred_test{akhiran}.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out_eks / f"pred_test{akhiran}.npy")]

    # Hasil simulasi selalu dipisah agar tidak menimpa metrics.json resmi
    if "simulasi" in sumber.lower():
        perintah += ["--out", str(out_eks / f"metrics_sintetis{akhiran}.json")]
    elif akhiran:
        # ablation/tuning pada data primer: tulis ke berkas sendiri, jangan timpa metrics.json resmi
        perintah += ["--out", str(out_eks / f"metrics{akhiran}.json")]

    env = {**os.environ, "PYTHONUTF8": "1"}
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)


if __name__ == "__main__":
    main()
