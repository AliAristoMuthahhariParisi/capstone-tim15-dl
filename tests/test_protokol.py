"""Uji otomatis modul protokol Tim 15 (kompatibel dengan pytest dan unittest)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data, pemotong  # noqa: E402


class TestProtokolTim15(unittest.TestCase):
    """Memastikan pemotong, filter, sakelar sebelum/sesudah, dan split anti-bocor berjalan benar."""

    def test_pemotong_buang_transien_1_detik(self) -> None:
        sr = pemotong.SR_BAWAAN
        sinyal = np.arange(int(pemotong.DURASI_KONDISI_DETIK * sr), dtype=np.float32)
        hasil = pemotong.potong(sinyal, sr=sr, durasi_target=pemotong.DURASI_EFEKTIF_DETIK)
        self.assertEqual(len(hasil), int(pemotong.DURASI_EFEKTIF_DETIK * sr))
        self.assertTrue(np.allclose(hasil, sinyal[sr:]))

    def test_filter_praproses_redam_dc_dan_frekuensi_rendah(self) -> None:
        sr = pemotong.SR_BAWAAN
        t = np.arange(int(3.0 * sr)) / sr
        dc_dan_dengung = 0.4 + 0.5 * np.sin(2 * np.pi * 25.0 * t)
        sinyal_ucapan = 0.2 * np.sin(2 * np.pi * 350.0 * t)
        gabungan = (dc_dan_dengung + sinyal_ucapan).astype(np.float32)

        tersaring = pemotong.filter_praproses(gabungan, sr=sr, cutoff_hz=pemotong.HPF_CUTOFF_HZ)
        self.assertLess(abs(float(np.mean(tersaring))), 1e-3)
        # Komponen 25 Hz harus jauh lebih teredam dibanding sinyal campuran awal
        self.assertLess(float(np.sqrt(np.mean(tersaring**2))), float(np.sqrt(np.mean(gabungan**2))))

    def test_sakelar_mode_sebelum_vs_sesudah_di_pemotong(self) -> None:
        sr = pemotong.SR_BAWAAN
        sinyal = np.random.default_rng(7).standard_normal(int(4.0 * sr)).astype(np.float32) + 0.5
        sebelum = pemotong.potong_sesuai_mode(sinyal, sr=sr, koreksi=False)
        sesudah = pemotong.potong_sesuai_mode(sinyal, sr=sr, koreksi=True)
        self.assertEqual(len(sebelum), int(4.0 * sr))
        self.assertEqual(len(sesudah), int(3.0 * sr))
        self.assertGreater(abs(float(np.mean(sebelum))), 0.1)
        self.assertLess(abs(float(np.mean(sesudah))), 1e-3)

    def test_pemisah_penutur_ketat_dan_anti_bocor(self) -> None:
        grup = np.array([f"P0{i}" for i in range(1, 7) for _ in range(40)])
        idx_tr, idx_va, idx_te = data._pisah_per_penutur(grup)
        data.periksa_anti_bocor(grup, idx_tr, idx_va, idx_te)

        self.assertEqual(len(idx_tr), 160)
        self.assertEqual(len(idx_va), 40)
        self.assertEqual(len(idx_te), 40)
        self.assertEqual(set(grup[idx_tr]), {"P01", "P02", "P03", "P04"})
        self.assertEqual(set(grup[idx_va]), {"P05"})
        self.assertEqual(set(grup[idx_te]), {"P06"})

        # Pastikan deteksi bocor gagal bila ada irisan penutur antara latih dan validasi
        with self.assertRaises(AssertionError):
            data.periksa_anti_bocor(grup, idx_tr, np.concatenate([idx_va[:39], idx_tr[:1]]), idx_te)

    def test_muat_sakelar_sebelum_dan_sesudah_serta_geser_label(self) -> None:
        with patch.object(data, "_folder_sesi", return_value=None):
            with patch.dict(os.environ, {"TIM15_PROTOKOL": "sesudah", "TIM15_GESER_LABEL": "0"}):
                Xtr1, ytr1, Xva1, yva1, Xte1, yte1 = data.muat()
                self.assertEqual(data.mode_aktif(), "sesudah")

            with patch.dict(os.environ, {"TIM15_PROTOKOL": "sebelum", "TIM15_GESER_LABEL": "2"}):
                Xtr0, ytr0, Xva0, yva0, Xte0, yte0 = data.muat()
                self.assertEqual(data.mode_aktif(), "sebelum")

        # Bentuk fitur selalu konsisten (N, 32, 40) agar kompatibel di semua jalur model
        self.assertEqual(Xtr1.shape, (160, 32, 40))
        self.assertEqual(Xva1.shape, (40, 32, 40))
        self.assertEqual(Xte1.shape, (40, 32, 40))
        self.assertEqual(Xtr0.shape, (160, 32, 40))
        # Mode sebelum vs sesudah menghasilkan matriks spektrogram yang berbeda
        self.assertFalse(np.allclose(Xtr1, Xtr0))
        # Geser label +2 hanya mengubah target latih, tidak membocorkan/mengubah y_val dan y_test
        self.assertTrue(np.array_equal(ytr0, (ytr1 + 2) % len(data.KALIMAT)))
        self.assertTrue(np.array_equal(yva0, yva1))
        self.assertTrue(np.array_equal(yte0, yte1))

    def test_konsistensi_data_hash_manifest(self) -> None:
        m = manifest.baca()
        self.assertEqual(len(m["berkas"]), 7)
        for berkas in m["berkas"]:
            self.assertTrue((AKAR / berkas).exists(), f"Berkas MANIFEST hilang: {berkas}")
        hash_split = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
        self.assertEqual(hash_split, "a565707907851999be537f7e1272a55d")


if __name__ == "__main__":
    unittest.main()
