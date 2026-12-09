import json
import math
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RUN_SCRIPT = BASE_DIR / "models" / "122450021" / "run.py"
EKS_DIR = BASE_DIR / "results" / "122450021" / "eksperimen"

EKSPERIMEN = [
    # 1. Tuning hyperparameter (seed 1)
    ["--seed", "1", "--lr", "1e-3", "--dropout", "0.2", "--epochs", "8", "--tag", "tune_lr1e3_d02"],
    ["--seed", "1", "--lr", "5e-4", "--dropout", "0.3", "--epochs", "8", "--tag", "tune_lr5e4_d03"],
    ["--seed", "1", "--lr", "1e-4", "--dropout", "0.5", "--epochs", "8", "--tag", "tune_lr1e4_d05"],
    # 2. Ablation study (3 variasi pada seed 1)
    ["--seed", "1", "--freeze-mode", "full", "--tag", "abl_full_freeze"],
    ["--seed", "1", "--freeze-mode", "none", "--tag", "abl_unfreeze_all"],
    ["--seed", "1", "--tanpa-masker", "--tag", "abl_tanpa_masker"],
    # 3. Konfigurasi akhir 3 seed
    ["--seed", "1", "--tag", "final_seed1"],
    ["--seed", "2", "--tag", "final_seed2"],
    ["--seed", "3", "--tag", "final_seed3"],
]

for idx, args in enumerate(EKSPERIMEN, 1):
    print(f"\n=== [{idx}/{len(EKSPERIMEN)}] Menjalankan: {' '.join(args)} ===", flush=True)
    subprocess.run([sys.executable, str(RUN_SCRIPT), *args], cwd=str(BASE_DIR), check=True)

print("\n=== REKAP SELURUH EKSPERIMEN ===", flush=True)
for f in sorted(EKS_DIR.glob("metrics_*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    print(f"{f.name:32s} -> {d['metrik']}")

s_vals = [json.loads((EKS_DIR / f"metrics_final_seed{s}.json").read_text(encoding="utf-8"))["metrik"] for s in (1, 2, 3)]
accs = [x["val_acc"] for x in s_vals]
f1s = [x["val_macro_f1"] for x in s_vals]
mean = lambda a: sum(a) / len(a)
std = lambda a: math.sqrt(sum((x - mean(a)) ** 2 for x in a) / (len(a) - 1))
print(f"\nREKAP 3 SEED -> val_acc: {mean(accs):.4f} +- {std(accs):.4f} | val_macro_f1: {mean(f1s):.4f} +- {std(f1s):.4f}")
