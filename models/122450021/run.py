import argparse
import inspect
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.protokol import data as protokol_data

NIM = "122450021"
RESULTS_DIR = BASE_DIR / "results" / NIM


def format_spektrogram_3kanal(X: np.ndarray) -> np.ndarray:
    """Mengubah spektrogram magnitudo ke format 4D (N, 3, H, W) untuk backbone MobileNetV2."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:
        n, f = X.shape
        sisi = int(np.ceil(np.sqrt(f)))
        pad = sisi * sisi - f
        if pad > 0:
            X = np.pad(X, ((0, 0), (0, pad)), mode="constant")
        X = X.reshape(n, sisi, sisi)

    if X.ndim == 3:
        X = np.repeat(X[:, np.newaxis, :, :], 3, axis=1)
    elif X.ndim == 4:
        if X.shape[-1] in (1, 3) and X.shape[1] not in (1, 3):
            X = np.transpose(X, (0, 3, 1, 2))
        if X.shape[1] == 1:
            X = np.repeat(X, 3, axis=1)
    return X


def latih_dan_prediksi_tl(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    epochs: int,
    seed: int,
    lr: float = 5e-4,
    dropout: float = 0.3,
    freeze_mode: str = "partial",
    gunakan_masker: bool = True,
) -> tuple[np.ndarray, dict]:
    """Adaptasi model pralatih MobileNetV2 dengan opsi masker spektrogram & pengukuran efisiensi."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr_3c = format_spektrogram_3kanal(X_train)
    X_ev_3c = format_spektrogram_3kanal(X_eval)

    y_train_arr = np.asarray(y_train)
    is_klasifikasi = y_train_arr.ndim == 1 and np.issubdtype(y_train_arr.dtype, np.integer)

    if is_klasifikasi:
        kelas_unik = np.unique(y_train_arr)
        num_classes = int(kelas_unik.max()) + 1
        y_tr_tensor = torch.tensor(y_train_arr, dtype=torch.long)
    else:
        target_shape = y_train_arr.shape[1:]
        out_dim = int(np.prod(target_shape))
        y_tr_tensor = torch.tensor(y_train_arr.reshape(len(y_train_arr), -1), dtype=torch.float32)

    try:
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features
    except Exception:
        backbone = mobilenet_v2(weights=None).features

    params = list(backbone.parameters())
    if freeze_mode == "full":
        for param in params:
            param.requires_grad = False
    elif freeze_mode == "none":
        for param in params:
            param.requires_grad = True
    else:
        for param in params[:-15]:
            param.requires_grad = False

    mask_net = (
        nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        if gunakan_masker
        else nn.Identity()
    )

    head = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(1280, num_classes if is_klasifikasi else out_dim),
    )

    mask_net = mask_net.to(device)
    backbone = backbone.to(device)
    head = head.to(device)

    trainable_params = (
        list(mask_net.parameters())
        + list(filter(lambda p: p.requires_grad, backbone.parameters()))
        + list(head.parameters())
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss() if is_klasifikasi else nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_3c), y_tr_tensor),
        batch_size=16,
        shuffle=True,
    )

    def forward_pass(bx_in: torch.Tensor) -> torch.Tensor:
        bx_res = F.interpolate(bx_in, size=(128, 128), mode="bilinear", align_corners=False)
        if gunakan_masker:
            bx_res = bx_res * mask_net(bx_res)
        feat = backbone(bx_res).mean(dim=(2, 3))
        return head(feat)

    mask_net.train()
    backbone.train()
    head.train()
    for ep in range(1, max(1, epochs) + 1):
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            logits = forward_pass(bx)
            loss = criterion(logits, by)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[{NIM}] Epoch {ep}/{epochs} - Loss: {total_loss / max(len(train_loader), 1):.4f}")

    mask_net.eval()
    backbone.eval()
    head.eval()
    preds = []
    eval_loader = DataLoader(TensorDataset(torch.tensor(X_ev_3c)), batch_size=32, shuffle=False)
    t_inf_mulai = time.perf_counter()
    with torch.no_grad():
        for (bx,) in eval_loader:
            bx = bx.to(device)
            out = forward_pass(bx)
            if is_klasifikasi:
                preds.append(out.argmax(dim=1).cpu().numpy())
            else:
                preds.append(out.view(len(bx), *target_shape).cpu().numpy())
    latensi_ms = ((time.perf_counter() - t_inf_mulai) * 1000.0) / max(len(X_ev_3c), 1)

    total_param = sum(p.numel() for p in mask_net.parameters()) + sum(p.numel() for p in backbone.parameters()) + sum(p.numel() for p in head.parameters())
    param_latih = sum(p.numel() for p in trainable_params)

    # Ekspor ONNX ringan untuk mengukur ukuran model (KB)
    onnx_kb = 0.0
    try:
        class WrapperTL(nn.Module):
            def __init__(self, m_net, b_net, h_net, use_m):
                super().__init__()
                self.m_net = m_net
                self.b_net = b_net
                self.h_net = h_net
                self.use_m = use_m

            def forward(self, x):
                x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
                if self.use_m:
                    x = x * self.m_net(x)
                f = self.b_net(x).mean(dim=(2, 3))
                return self.h_net(f)

        wrapper = WrapperTL(mask_net, backbone, head, gunakan_masker).cpu().eval()
        dummy = torch.randn(1, 3, 32, 40)
        onnx_tmp = RESULTS_DIR / "tl_final.onnx"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(wrapper, dummy, str(onnx_tmp), opset_version=13)
        if onnx_tmp.exists():
            onnx_kb = round(onnx_tmp.stat().st_size / 1024.0, 2)
    except Exception:
        onnx_kb = round((total_param * 4) / 1024.0, 2)

    info_efisiensi = {
        "jumlah_parameter_total": int(total_param),
        "jumlah_parameter_latih": int(param_latih),
        "ukuran_onnx_kb": onnx_kb,
        "latensi_inferensi_ms": round(latensi_ms, 2),
    }
    return np.concatenate(preds, axis=0), info_efisiensi


def muat_data_protokol(final: bool):
    sig = inspect.signature(protokol_data.muat)
    if "final" in sig.parameters:
        return protokol_data.muat(final=final)
    return protokol_data.muat()


def jalankan_evaluasi_cli(pred_path: Path, seed: int, durasi: float):
    """Memanggil src.common.evaluate sesuai argumen wajib CLI."""
    import torch

    perangkat = "cuda" if torch.cuda.is_available() else "cpu laptop"
    cmd = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim",
        NIM,
        "--model",
        "tl",
        "--seed",
        str(seed),
        "--pred-val",
        str(pred_path),
        "--durasi",
        f"{durasi:.1f}",
        "--perangkat",
        perangkat,
    ]
    subprocess.run(cmd, cwd=str(BASE_DIR), check=True)


def main():
    parser = argparse.ArgumentParser(description=f"[TL] Transfer Learning Spektrogram - NIM {NIM}")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--freeze-mode", choices=["partial", "full", "none"], default="partial")
    parser.add_argument("--tanpa-masker", action="store_true", help="Nonaktifkan kepala penaksir masker spektrogram (ablation)")
    parser.add_argument("--tag", type=str, default="", help="Label eksperimen agar disimpan di results/122450021/eksperimen/")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()

    t_mulai = time.time()
    data = muat_data_protokol(final=args.final)
    if isinstance(data, dict):
        X_train, y_train = data["X_train"], data["y_train"]
        X_eval = data["X_test"] if (args.final and "X_test" in data) else data["X_val"]
    else:
        X_train, y_train, X_eval = data[0], data[1], data[2]

    gunakan_masker = not args.tanpa_masker
    y_pred, info_efisiensi = latih_dan_prediksi_tl(
        X_train=X_train,
        y_train=y_train,
        X_eval=X_eval,
        epochs=args.epochs,
        seed=args.seed,
        lr=args.lr,
        dropout=args.dropout,
        freeze_mode=args.freeze_mode,
        gunakan_masker=gunakan_masker,
    )
    durasi = time.time() - t_mulai

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_json = RESULTS_DIR / "metrics.json"
    backup_metrics = metrics_json.read_text(encoding="utf-8") if (args.tag and metrics_json.exists()) else None

    pred_path = RESULTS_DIR / "pred_val.npy"
    np.save(pred_path, y_pred)

    jalankan_evaluasi_cli(pred_path, seed=args.seed, durasi=durasi)

    y_val_sisa = RESULTS_DIR / "y_val.npy"
    if y_val_sisa.exists():
        y_val_sisa.unlink()

    if metrics_json.exists():
        data_metrik = json.loads(metrics_json.read_text(encoding="utf-8"))
        data_metrik["konfigurasi"] = {
            "freeze_mode": args.freeze_mode,
            "lr": args.lr,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "gunakan_masker": gunakan_masker,
        }
        data_metrik["efisiensi"] = info_efisiensi
        metrics_json.write_text(json.dumps(data_metrik, indent=2), encoding="utf-8")

        if args.tag:
            eks_dir = RESULTS_DIR / "eksperimen"
            eks_dir.mkdir(parents=True, exist_ok=True)
            tujuan = eks_dir / f"metrics_{args.tag}.json"
            shutil.copy2(metrics_json, tujuan)
            if backup_metrics is not None:
                metrics_json.write_text(backup_metrics, encoding="utf-8")
            print(f"[{NIM}] Eksperimen '{args.tag}' tersimpan di {tujuan.relative_to(BASE_DIR)}")
        else:
            print(f"[{NIM}] Selesai! Hasil tersimpan di {metrics_json.relative_to(BASE_DIR)}")
            print(metrics_json.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
