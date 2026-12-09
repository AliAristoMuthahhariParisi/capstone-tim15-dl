"""Satu perintah reproduksi tim.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...] [--rakit-saja]

Menjalankan baseline dosen (``src.common.baseline``) dan ``models/<nim>/run.py`` setiap anggota
untuk tiap seed, memverifikasi keseragaman ``data_hash``, lalu merakit ``reports/hasil_komparasi.md``
dalam format rerata ± simpangan baku dari 3 seed.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    subprocess.run(perintah, check=True, cwd=AKAR)


def hitung_mean_std(nilai: list[float]) -> tuple[float, float]:
    n = len(nilai)
    rerata = sum(nilai) / n
    if n < 2:
        return rerata, 0.0
    varian = sum((x - rerata) ** 2 for x in nilai) / (n - 1)
    return rerata, math.sqrt(varian)


def ekstrak_metrik_utama(h: dict) -> tuple[str, float | None, str, float | None]:
    mt = h.get("metrik") or h.get("metrics") or {}
    if "val_acc" in mt:
        return (
            "val_acc",
            float(mt["val_acc"]),
            "val_macro_f1",
            float(mt["val_macro_f1"]) if "val_macro_f1" in mt else None,
        )
    if "si_sdr_peningkatan" in mt:
        return (
            "delta_si_sdr_db",
            float(mt["si_sdr_peningkatan"]),
            "akurasi_perintah",
            float(mt["akurasi_perintah"]) if "akurasi_perintah" in mt else None,
        )
    if "delta_si_sdr" in h:
        return ("delta_si_sdr_db", float(h["delta_si_sdr"]), "snr_0_db", float(h.get("snr_0", 0.0)))
    return ("—", None, "—", None)


def muat_hasil_tersimpan(ringkas: dict[str, list[dict]], hanya: list[str] | None, seeds: list[int]) -> None:
    for p in sorted((AKAR / "results").iterdir()):
        if not p.is_dir() or p.name == "baseline":
            continue
        if hanya is not None and p.name not in hanya:
            continue
        mj = p / "metrics.json"
        if not mj.exists() or p.name in ringkas:
            continue

        utama = json.loads(mj.read_text("utf-8"))
        daftar_seed: list[dict] = []

        if isinstance(utama.get("per_seed"), dict):
            for s in seeds:
                s_str = str(s)
                if s_str in utama["per_seed"]:
                    entri = dict(utama)
                    entri["seed"] = s
                    sub = utama["per_seed"][s_str]
                    if "val_acc" in sub:
                        entri["metrik"] = sub
                    elif "delta_si_sdr" in sub:
                        entri["metrik"] = {
                            "si_sdr_peningkatan": sub["delta_si_sdr"],
                            "akurasi_perintah": utama.get("metrik", {}).get("akurasi_perintah", 0.0),
                        }
                    daftar_seed.append(entri)

        if len(daftar_seed) < len(seeds):
            daftar_seed = []
            eks_dir = p / "eksperimen"
            for s in seeds:
                f_seed = eks_dir / f"metrics_final_seed{s}.json"
                if s == 1:
                    daftar_seed.append(utama)
                elif f_seed.exists():
                    daftar_seed.append(json.loads(f_seed.read_text("utf-8")))

        ringkas[p.name] = daftar_seed if daftar_seed else [utama]


def format_baris_detail(nim: str, h: dict) -> str:
    mt = h.get("metrik") or h.get("metrics") or {}
    model = h.get("model", "-")
    seed = str(h.get("seed", "-"))
    durasi = f"{h['durasi_detik']:.1f}" if "durasi_detik" in h else "—"
    perangkat = h.get("perangkat", "—")
    d_hash = h.get("data_hash", "—")[:12]

    if "val_acc" in mt:
        val_acc = f"{mt['val_acc']:.4f}"
        val_f1 = f"{mt['val_macro_f1']:.4f}" if "val_macro_f1" in mt else "—"
    elif "si_sdr_peningkatan" in mt:
        val_acc = f"{mt.get('akurasi_perintah', 0.0):.4f} (perintah)"
        val_f1 = f"SI-SDR {mt['si_sdr_peningkatan']:.4f} dB"
    else:
        val_acc = "—"
        val_f1 = "—"

    test_str = f"{mt['test_acc']:.4f}" if "test_acc" in mt else "—"
    return f"| {nim} | {model} | {seed} | {val_acc} | {val_f1} | {test_str} | {durasi} | {perangkat} | `{d_hash}...` |"


def format_baris_rekap(nim: str, daftar: list[dict]) -> str:
    contoh = daftar[0]
    model = contoh.get("model", "-")
    n_seed = len(daftar)
    perangkat = contoh.get("perangkat", "—")
    d_hash = contoh.get("data_hash", "—")[:12]

    durasi_list = [float(x["durasi_detik"]) for x in daftar if "durasi_detik" in x]
    durasi_str = f"{sum(durasi_list)/len(durasi_list):.1f}" if durasi_list else "—"

    m1_vals: list[float] = []
    m2_vals: list[float] = []
    nama_m1 = "—"
    for x in daftar:
        nm1, v1, _, v2 = ekstrak_metrik_utama(x)
        nama_m1 = nm1
        if v1 is not None:
            m1_vals.append(v1)
        if v2 is not None:
            m2_vals.append(v2)

    if nama_m1 == "val_acc" and m1_vals:
        r1, s1 = hitung_mean_std(m1_vals)
        kol_m1 = f"{r1:.4f} ± {s1:.4f}"
        if m2_vals:
            r2, s2 = hitung_mean_std(m2_vals)
            kol_m2 = f"{r2:.4f} ± {s2:.4f}"
        else:
            kol_m2 = "—"
    elif nama_m1 == "delta_si_sdr_db" and m1_vals:
        r1, s1 = hitung_mean_std(m1_vals)
        kol_m1 = "0.0000 ± 0.0000 (perintah)"
        kol_m2 = f"SI-SDR {r1:.4f} ± {s1:.4f} dB"
    else:
        kol_m1 = "—"
        kol_m2 = "—"

    return f"| {nim} | {model} | {n_seed} | **{kol_m1}** | **{kol_m2}** | {durasi_str} | {perangkat} | `{d_hash}...` |"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    ap.add_argument("--rakit-saja", action="store_true", help="Rakit tabel dari results/*/metrics.json tanpa melatih ulang")
    a = ap.parse_args()

    ringkas: dict[str, list[dict]] = {}

    if not a.rakit_saja:
        if not a.tanpa_baseline:
            jalankan([sys.executable, "-m", "src.common.baseline", "--seed", str(a.seeds[0])])
        anggota = sorted(
            p for p in (AKAR / "models").iterdir()
            if p.is_dir() and (p / "run.py").exists()
            and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya)
        )
        for m in anggota:
            for s in a.seeds:
                perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
                if a.final and s == a.seeds[-1]:
                    perintah.append("--final")
                jalankan(perintah)
                hasil = json.loads((AKAR / "results" / m.name / "metrics.json").read_text("utf-8"))
                ringkas.setdefault(m.name, []).append(hasil)
    else:
        muat_hasil_tersimpan(ringkas, a.hanya, a.seeds)

    bl = AKAR / "results" / "baseline" / "metrics.json"
    bl_daftar: list[dict] = []
    if bl.exists():
        bl_json = json.loads(bl.read_text("utf-8"))
        if isinstance(bl_json.get("per_seed"), dict):
            for s in a.seeds:
                if str(s) in bl_json["per_seed"]:
                    ent = dict(bl_json)
                    ent["seed"] = s
                    ent["metrik"] = {
                        "si_sdr_peningkatan": bl_json["per_seed"][str(s)]["delta_si_sdr"],
                        "akurasi_perintah": bl_json.get("metrik", {}).get("akurasi_perintah", 0.0),
                    }
                    bl_daftar.append(ent)
        if not bl_daftar:
            bl_daftar = [bl_json]

    semua_hash = set()
    for d in bl_daftar:
        if "data_hash" in d:
            semua_hash.add(d["data_hash"])
    for daftar in ringkas.values():
        for d in daftar:
            if "data_hash" in d:
                semua_hash.add(d["data_hash"])

    status_hash = (
        f"SERAGAM (`{next(iter(semua_hash))}`)"
        if len(semua_hash) == 1
        else f"PERINGATAN: Ditemukan {len(semua_hash)} hash berbeda ({', '.join(sorted(semua_hash))})"
    )

    rekap_baris = [
        "| NIM | Model | Jumlah Seed | val_acc (Rerata ± SB) | val_macro_f1 / ΔSI-SDR (Rerata ± SB) | Rerata Durasi (s) | Perangkat | data_hash |",
        "|---|---|---:|---|---|---:|---|---|",
    ]
    if bl_daftar:
        rekap_baris.append(format_baris_rekap("baseline", bl_daftar))
    for nim, daftar in ringkas.items():
        rekap_baris.append(format_baris_rekap(nim, daftar))

    detail_baris = [
        "| NIM | Model | seed | val_acc | val_macro_f1 / ΔSI-SDR | test_acc | durasi (s) | perangkat | data_hash |",
        "|---|---|---:|---|---|---|---|---|---|",
    ]
    for h in bl_daftar:
        detail_baris.append(format_baris_detail("baseline", h))
    for nim, daftar in ringkas.items():
        for h in daftar:
            detail_baris.append(format_baris_detail(nim, h))

    isi_laporan = (
        "# Hasil Komparasi Tim 15 (Dibangkitkan Otomatis oleh `run_all.py`)\n\n"
        f"- **Status Verifikasi `data_hash`:** {status_hash}\n"
        f"- **Daftar Seed Evaluasi:** `{a.seeds}`\n\n"
        "## 1. Rekapitulasi Konfigurasi Akhir (Rerata ± Simpangan Baku)\n\n"
        + "\n".join(rekap_baris)
        + "\n\n## 2. Rincian Eksekusi Per Seed\n\n"
        + "\n".join(detail_baris)
        + "\n"
    )

    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text(isi_laporan, encoding="utf-8")
    print("tabel komparasi ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
