"""Model jalur CNN 2D — Tim 15, NIM 123450074.

Arsitektur:
    CNN 2D dengan blok penaksir masker spektrogram (time-frequency mask) dan
    ekstraksi ciri konvolusi 2D untuk klasifikasi 10 kelas perintah ucapan.

Pemakaian:
    python models/123450074/run.py --seed 1 [--epochs 15] [--final]
    # variasi untuk tuning / ablation (Sprint 2):
    python models/123450074/run.py --seed 1 --dropout 0.3 --lr 0.001 --tag tune_lr1e3_ep15_d03
    python models/123450074/run.py --seed 1 --tanpa-masker --tag abl_tanpa_masker
"""
from __future__ import annotations

import argparse
import io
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
JALUR = "cnn"


def bangun_cnn(
    n_kelas: int,
    base_ch: int = 32,
    dropout: float = 0.3,
    pakai_masker: bool = True,
    masker_mode: str = "tanh",
):
    """Bangun model CNN 2D penaksir masker spektrogram dan klasifikasi perintah."""
    import torch
    import torch.nn as nn

    c1 = base_ch
    c2 = base_ch * 2
    mask_ch = max(8, base_ch // 2)

    class CNNMaskerSpektrogram(nn.Module):
        def __init__(self, jumlah_kelas: int) -> None:
            super().__init__()
            self.pakai_masker = pakai_masker
            self.masker_mode = masker_mode
            if pakai_masker:
                akt = nn.Sigmoid() if masker_mode == "sigmoid" else nn.Tanh()
                # Blok penaksir masker waktu-frekuensi residual/multiplikatif
                self.penaksir_masker = nn.Sequential(
                    nn.Conv2d(1, mask_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(mask_ch),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(mask_ch, 1, kernel_size=3, padding=1),
                    akt,
                )
            else:
                self.penaksir_masker = None

            # Blok ekstraksi ciri konvolusi 2D pada spektrogram
            self.fitur = nn.Sequential(
                nn.Conv2d(1, c1, kernel_size=3, padding=1),
                nn.BatchNorm2d(c1),
                nn.ReLU(inplace=True),
                nn.Conv2d(c1, c1, kernel_size=3, padding=1),
                nn.BatchNorm2d(c1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(c1, c2, kernel_size=3, padding=1),
                nn.BatchNorm2d(c2),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d((2, 2)),
            )
            self.kepala = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=dropout),
                nn.Linear(c2 * 4, jumlah_kelas),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.penaksir_masker is not None:
                masker = self.penaksir_masker(x)
                x_bersih = x * masker if self.masker_mode == "sigmoid" else x + masker
            else:
                x_bersih = x
            ciri = self.fitur(x_bersih)
            return self.kepala(ciri)

    return CNNMaskerSpektrogram(n_kelas)


def ukur_ukuran_dan_latensi(model, x_contoh) -> tuple[float, float]:
    """Ukur ukuran state_dict model (KB) dan latensi inferensi per sampel (ms)."""
    import torch

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    ukuran_kb = len(buf.getvalue()) / 1024.0

    model.eval()
    with torch.no_grad():
        for _ in range(10):
            _ = model(x_contoh)
        n_uji = 200
        t0 = time.perf_counter()
        for _ in range(n_uji):
            _ = model(x_contoh)
        latensi_ms = (time.perf_counter() - t0) / n_uji * 1000.0
    return ukuran_kb, latensi_ms


def latih_dan_prediksi(
    seed: int,
    final: bool,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 5e-4,
    wd: float = 1e-3,
    base_ch: int = 32,
    dropout: float = 0.5,
    pakai_masker: bool = True,
    masker_mode: str = "tanh",
    geser_label: int = 0,
    benchmark: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Muat data protokol tim, latih CNN 2D, dan kembalikan prediksi val (dan test)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    sumber = data.sumber_data()

    assert Xtr.ndim == 3, f"Masukan spektrogram harus 3D [N, frame, bin], ditemukan {Xtr.shape}"
    n_kelas = len(data.KALIMAT)

    # Uji ablation pergeseran label (+2) bila diminta (hanya memengaruhi target latih)
    ytr_use = (np.asarray(ytr, dtype=np.int64) + geser_label) % n_kelas

    def ke_tensor(X: np.ndarray) -> torch.Tensor:
        # Tambah dimensi kanal [N, 1, frame, bin] untuk Conv2d
        return torch.tensor(np.asarray(X, dtype=np.float32)).unsqueeze(1)

    Xtr_t = ke_tensor(Xtr)
    ytr_t = torch.tensor(ytr_use, dtype=torch.long)
    Xva_t = ke_tensor(Xva)

    model = bangun_cnn(
        n_kelas=n_kelas,
        base_ch=base_ch,
        dropout=dropout,
        pakai_masker=pakai_masker,
        masker_mode=masker_mode,
    )
    n_param = sum(p.numel() for p in model.parameters())
    print(f"sumber data : {sumber}")
    print(f"masukan     : latih {tuple(Xtr_t.shape)}, validasi {tuple(Xva_t.shape)}")
    print(
        f"model       : CNN 2D base_ch={base_ch} masker={pakai_masker}({masker_mode}) "
        f"dropout={dropout} lr={lr} ep={epochs} geser={geser_label} ({n_param:,} parameter, {n_kelas} kelas)"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    rugi_fn = nn.CrossEntropyLoss()

    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        model.train()
        urutan = rng.permutation(len(Xtr_t))
        total_rugi = 0.0
        for i in range(0, len(urutan), batch_size):
            idx = urutan[i : i + batch_size]
            opt.zero_grad()
            keluar = model(Xtr_t[idx])
            rugi = rugi_fn(keluar, ytr_t[idx])
            rugi.backward()
            opt.step()
            total_rugi += float(rugi.item()) * len(idx)

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                pred_ep = model(Xva_t).argmax(dim=1).numpy()
                acc_va = float((pred_ep == yva).mean())
            print(f"  epoch {ep:2d}/{epochs}  loss={total_rugi / len(Xtr_t):.4f}  val_acc={acc_va:.4f}")

    model.eval()
    with torch.no_grad():
        logits_val = model(Xva_t)
        assert logits_val.shape == (len(Xva), n_kelas), f"Bentuk keluaran tidak sesuai: {logits_val.shape}"
        pred_val = logits_val.argmax(dim=1).numpy().astype(np.int64)
        pred_test = (
            model(ke_tensor(Xte)).argmax(dim=1).numpy().astype(np.int64)
            if final and Xte is not None
            else None
        )

    if benchmark:
        kb, ms = ukur_ukuran_dan_latensi(model, Xva_t[:1])
        print(f"profil      : ukuran state_dict={kb:.2f} KB, latensi 1 sampel (3 dtk)={ms:.3f} ms")

    return pred_val, pred_test, sumber


def main() -> None:
    ap = argparse.ArgumentParser(description="Jalur CNN 2D Tim 15")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--tanpa-masker", action="store_true")
    ap.add_argument("--masker-mode", choices=["tanh", "sigmoid"], default="tanh")
    ap.add_argument("--geser-label", type=int, default=0)
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--tag", default="", help="akhiran nama berkas hasil eksperimen, mis. abl_tanpa_masker")
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    t0 = time.time()
    pred_val, pred_test, sumber = latih_dan_prediksi(
        a.seed,
        a.final,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        wd=a.wd,
        base_ch=a.base_ch,
        dropout=a.dropout,
        pakai_masker=not a.tanpa_masker,
        masker_mode=a.masker_mode,
        geser_label=a.geser_label,
        benchmark=a.benchmark,
    )
    durasi = time.time() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    akhiran = f"_{a.tag}" if a.tag else ""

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

    # Metrik pada data simulasi atau tag eksperimen dipisah agar tidak menimpa metrics.json resmi
    if "simulasi" in sumber.lower():
        perintah += ["--out", str(out_eks / f"metrics_sintetis{akhiran}.json")]
    elif akhiran:
        perintah += ["--out", str(out_eks / f"metrics{akhiran}.json")]

    env = {**os.environ, "PYTHONUTF8": "1"}
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)


if __name__ == "__main__":
    main()
