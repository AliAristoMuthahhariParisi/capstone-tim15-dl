"""Ablation protokol "sebelum vs sesudah koreksi" + SI-SDR masukan (kartu #28, NIM 123450088).

Menjawab dua hal yang diminta pembimbing tetapi belum ada jejaknya di repo:

1. DoD A - ablation wajib: sebelum vs sesudah koreksi protokol.
   Dikerjakan pada SISI LABEL (klasifikasi) memakai jalur RNN, karena di sinilah
   perbedaan protokol benar-benar mengubah masukan model:
       sebelum : 4,0 detik utuh, tanpa buang transien, tanpa tapis HPF 80 Hz
       sesudah : 3,0 detik (buang 1,0 detik awal) + tapis HPF 80 Hz
   Konfigurasi akhir RNN, seed 1, 60 epoch, metrik val_acc + macro-F1 pada P05.
   (Kartu #28 menerima ablation sebelum/sesudah "pada pasangan/label"; sisi label dipilih
   karena jalur AE terkunci pada jendela 3 detik sehingga tidak bisa dibandingkan adil.)

2. SI-SDR masukan per SNR = baris "tanpa-bersih": SI-SDR campuran mentah terhadap sinyal
   bersih, tanpa model apa pun. Dipakai sebagai pembanding saat membaca ΔSI-SDR AE/Wiener.

Tidak melatih ulang AE, tidak menyentuh folder anggota lain. Model AE hanya dipakai
sebagai artefak untuk menghitung SI-SDR masukan pada campuran yang sama.

Pemakaian:
    python models/123450088/ablation_protokol.py
Keluaran:
    results/123450088/eksperimen/metrics_abl_protokol_rnn_sebelum.json
    results/123450088/eksperimen/metrics_abl_protokol_rnn_sesudah.json
    results/123450088/si_sdr_masukan.json
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

HASIL = AKAR / "results" / "123450088"
EKS = HASIL / "eksperimen"


def muat_modul(nama: str, berkas: Path):
    spec = importlib.util.spec_from_file_location(nama, berkas)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def makro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-F1 tanpa sklearn, aman untuk kelas yang tidak muncul."""
    kelas = np.unique(np.concatenate([y_true, y_pred]))
    f1s = []
    for k in kelas:
        tp = int(np.sum((y_pred == k) & (y_true == k)))
        fp = int(np.sum((y_pred == k) & (y_true != k)))
        fn = int(np.sum((y_pred != k) & (y_true == k)))
        if tp == 0:
            f1s.append(0.0)
            continue
        pres = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(0.0 if (pres + rec) == 0 else 2 * pres * rec / (pres + rec))
    return float(np.mean(f1s))


# --------------------------------------------------------------------------- 1. RNN: label
def ablation_rnn(run_mod) -> list[dict]:
    """Latih RNN konfigurasi akhir pada mode sebelum vs sesudah, seed 1."""
    from src.protokol import data

    hasil = []
    for mode in ("sebelum", "sesudah"):
        os.environ["TIM15_PROTOKOL"] = mode
        print(f"\n=== RNN mode protokol: {mode} ===")
        pred_val, _, sumber = run_mod.latih_dan_prediksi(
            seed=1, final=False, epochs=60, batch_size=32, lr=1e-3, wd=1e-4,
            hidden=64, layers=1, bidir=False, pakai_masker=True, dropout=0.2, sel="lstm",
        )
        _, _, _, yva, _, _ = data.muat()
        yva = np.asarray(yva)
        acc = float((pred_val == yva).mean())
        f1 = makro_f1(yva, pred_val)
        n_sample = int(len(yva))
        benar = int((pred_val == yva).sum())
        hasil.append({
            "mode_protokol": mode,
            "seed": 1,
            "val_acc": round(acc, 4),
            "val_macro_f1": round(f1, 4),
            "n_val": n_sample,
            "jumlah_benar": benar,
            "satu_jawaban_setara": round(1.0 / n_sample, 4),
            "sumber_data": sumber,
        })
        print(f"  -> val_acc={acc:.4f}  macro_f1={f1:.4f}  benar={benar}/{n_sample}")
    os.environ.pop("TIM15_PROTOKOL", None)
    return hasil


# --------------------------------------------------------------------------- 2. SI-SDR masukan
def si_sdr_masukan() -> dict:
    """SI-SDR campuran mentah ('tanpa-bersih') per SNR, 3 seed."""
    ae = muat_modul("ae_run", AKAR / "models" / "123450082" / "run.py")
    data = ae.muat_sesi_train_val()
    klip = data["val_bersih"]
    pool = data["val_bising_pool"]

    per_seed = {}
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed * 1000 + 15)
        per_snr = {str(int(s)): [] for s in ae.SNR_LIST}
        semua = []
        for k in klip:
            s = k["audio"]
            L = len(s)
            for snr in ae.SNR_LIST:
                if len(pool) <= L:
                    sumber = np.tile(pool, int(np.ceil(L / len(pool))) + 1)
                else:
                    sumber = pool
                mulai = int(rng.integers(0, len(sumber) - L))
                campuran, _ = ae.campur_snr(s, sumber[mulai:mulai + L], snr)
                v = ae.hitung_si_sdr(s, campuran)
                per_snr[str(int(snr))].append(v)
                semua.append(v)
        per_seed[str(seed)] = {
            "rata": round(float(np.mean(semua)), 4),
            "per_snr": {k: round(float(np.mean(v)), 4) for k, v in per_snr.items()},
        }
    nilai = [per_seed[str(s)]["rata"] for s in (1, 2, 3)]
    return {
        "keterangan": "SI-SDR campuran mentah vs sinyal bersih (tanpa model = baris 'tanpa-bersih')",
        "n_klip": len(klip),
        "n_pasangan_per_seed": len(klip) * len(ae.SNR_LIST),
        "per_seed": per_seed,
        "rata": round(float(np.mean(nilai)), 4),
        "sb": round(float(np.std(nilai)), 4),
        "per_snr_rata": {
            k: round(float(np.mean([per_seed[str(s)]["per_snr"][k] for s in (1, 2, 3)])), 4)
            for k in ("-5", "0", "5")
        },
        "per_snr_sb": {
            k: round(float(np.std([per_seed[str(s)]["per_snr"][k] for s in (1, 2, 3)])), 4)
            for k in ("-5", "0", "5")
        },
    }


def main() -> None:
    EKS.mkdir(parents=True, exist_ok=True)
    run_mod = muat_modul("rnn_run", AKAR / "models" / "123450088" / "run.py")

    print("=" * 70)
    print("1. ABLATION PROTOKOL (DoD A) - RNN sebelum vs sesudah, seed 1")
    print("=" * 70)
    rnn_hasil = ablation_rnn(run_mod)
    for r in rnn_hasil:
        (EKS / f"metrics_abl_protokol_rnn_{r['mode_protokol']}.json").write_text(
            json.dumps(r, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + "=" * 70)
    print("2. SI-SDR MASUKAN (baris tanpa-bersih), 3 seed")
    print("=" * 70)
    masukan = si_sdr_masukan()
    print(f"  rata {masukan['rata']:+.3f} ± {masukan['sb']:.3f} dB")
    print(f"  per SNR: {masukan['per_snr_rata']}")
    (HASIL / "si_sdr_masukan.json").write_text(
        json.dumps(masukan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\nSELESAI.")


if __name__ == "__main__":
    main()
