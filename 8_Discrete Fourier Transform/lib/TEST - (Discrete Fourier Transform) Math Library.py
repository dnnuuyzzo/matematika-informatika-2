"""
Unit Test untuk Library Matematis Mandiri Discrete Fourier Transform (DFT).

Pengujian ini memverifikasi ketepatan matematis implementasi DFT manual,
DFT berbasis matriks, IDFT, spektrum amplitudo, spektrum fase, Teorema Parseval,
simetri konjugat sinyal riil, ekstraksi puncak frekuensi, serta penanganan galat.

RUMUS MATEMATIS YANG DIVERIFIKASI:
1. Kesetaraan dft_manual(x) == dft_matrix(x) dengan galat < 1e-11
2. Puncak eksak sinyal sinusoidal murni pada bin k_0 dengan amplitudo A
3. Ketepatan sudut fase eksak phi[k_0] = pi / 4 rad
4. Rekonstruksi sempurna IDFT(DFT(x)) == x dengan galat < 1e-11
5. Teorema Parseval: sum |x[n]|^2 == (1/N) * sum |X[k]|^2
6. Simetri konjugat: X[N - k] == conj(X[k]) untuk sinyal riil
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np


def _muat_library_dft():
    """Memuat modul LIBRARY - (Discrete Fourier Transform) Math Library.py secara dinamis."""
    path_lib = (
        Path(__file__).resolve().parent
        / "LIBRARY - (Discrete Fourier Transform) Math Library.py"
    )
    spec = importlib.util.spec_from_file_location("dft_math_lib", path_lib)
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuat modul dari {path_lib}")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


dft_lib = _muat_library_dft()


class TestDiscreteFourierTransformMathLibrary(unittest.TestCase):
    """Kumpulan pengujian unit untuk memvalidasi kebenaran matematis library DFT."""

    def test_dft_manual_vs_matrix(self) -> None:
        """Memastikan dft_manual dan dft_matrix menghasilkan koefisien identik."""
        n = 64
        x = [
            1.2 * math.cos(2.0 * math.pi * 5 * idx / n)
            - 0.7 * math.sin(2.0 * math.pi * 13 * idx / n)
            + 0.3
            for idx in range(n)
        ]
        hasil_manual = dft_lib.dft_manual(x)
        hasil_matriks = dft_lib.dft_matrix(x)

        galat_maks = max(abs(a - b) for a, b in zip(hasil_manual, hasil_matriks))
        self.assertLess(galat_maks, 1e-11)

    def test_sinusoid_murni_puncak_eksak_pada_bin_k(self) -> None:
        """Sinyal kosinus murni pada bin k=7 harus menghasilkan puncak eksak di bin 7."""
        n = 64
        fs = 640.0
        k_target = 7
        amp_target = 2.5
        f_target = k_target * fs / n

        t = np.arange(n) / fs
        x = amp_target * np.cos(2.0 * np.pi * f_target * t)

        X = dft_lib.dft_manual(x)
        freqs = dft_lib.bin_frekuensi(n, fs, satu_sisi=True)
        amps = dft_lib.spektrum_amplitudo(X)

        f_dom, a_dom, bin_dom = dft_lib.frekuensi_dominan(freqs, amps, f_min=1.0)
        self.assertEqual(bin_dom, k_target)
        self.assertAlmostEqual(f_dom, f_target, places=11)
        self.assertAlmostEqual(a_dom, amp_target, places=11)

        # Bin selain k_target harus bernilai nol (hingga presisi mesin)
        for idx, nilai_amp in enumerate(amps):
            if idx != k_target:
                self.assertLess(nilai_amp, 1e-11)

    def test_fase_eksak_pi_per_empat(self) -> None:
        """Memverifikasi fase eksak phi[k_0] = pi/4 untuk kosinus bergeser fase pi/4."""
        n = 64
        k_target = 5
        fase_target = math.pi / 4.0
        amp_target = 1.8

        x = [
            amp_target * math.cos(2.0 * math.pi * k_target * idx / n + fase_target)
            for idx in range(n)
        ]
        X = dft_lib.dft_manual(x)
        amps = dft_lib.spektrum_amplitudo(X)
        fase = dft_lib.spektrum_fase(X, satu_sisi=True, ambang_magnitudo=1e-6)

        self.assertAlmostEqual(amps[k_target], amp_target, places=11)
        self.assertAlmostEqual(fase[k_target], fase_target, places=11)

    def test_rekonstruksi_dft_idft(self) -> None:
        """Memastikan IDFT(DFT(x)) merekonstruksi sinyal asli dengan galat < 1e-11."""
        n = 48
        x_asli = [
            math.sin(0.25 * idx) + 0.4 * math.cos(0.9 * idx) - 0.15
            for idx in range(n)
        ]

        X_manual = dft_lib.dft_manual(x_asli)
        x_rek_manual = dft_lib.idft_manual(X_manual)
        galat_manual = max(abs(a - b.real) for a, b in zip(x_asli, x_rek_manual))
        imajiner_maks = max(abs(b.imag) for b in x_rek_manual)
        self.assertLess(galat_manual, 1e-11)
        self.assertLess(imajiner_maks, 1e-11)

        X_mat = dft_lib.dft_matrix(x_asli)
        x_rek_mat = dft_lib.idft_matrix(X_mat)
        galat_mat = float(np.max(np.abs(np.asarray(x_asli) - x_rek_mat.real)))
        self.assertLess(galat_mat, 1e-11)

    def test_teorema_parseval(self) -> None:
        """Memverifikasi kekekalan energi Parseval antara domain waktu dan frekuensi."""
        rng = np.random.default_rng(123)
        x = rng.standard_normal(64)
        X = dft_lib.dft_matrix(x)
        hasil = dft_lib.verifikasi_parseval(x, X, tol=1e-11)

        self.assertTrue(hasil["valid"])
        self.assertLess(hasil["selisih_absolut"], 1e-11)

    def test_simetri_konjugat_sinyal_riil(self) -> None:
        """Memverifikasi X[N - k] = conj(X[k]) untuk sinyal riil acak."""
        rng = np.random.default_rng(99)
        for panjang in (32, 33):
            x = rng.standard_normal(panjang)
            X = dft_lib.dft_manual(x)
            cek = dft_lib.verifikasi_simetri_konjugat(X, tol=1e-11)
            self.assertTrue(cek["valid"])
            self.assertLess(cek["galat_maksimum"], 1e-11)

    def test_spektrum_energi_dan_puncak_ganda(self) -> None:
        """Memastikan energi ternormalisasi berjumlah 1 dan puncak terpisah terdeteksi."""
        n = 256
        fs = 2560.0
        t = np.arange(n) / fs
        x = 2.0 * np.cos(2.0 * np.pi * 200.0 * t) + 1.0 * np.cos(2.0 * np.pi * 550.0 * t)

        X = dft_lib.dft_matrix(x)
        energi_norm = dft_lib.spektrum_energi_ternormalisasi(X, satu_sisi=True)
        self.assertAlmostEqual(float(np.sum(energi_norm)), 1.0, places=12)

        freqs = dft_lib.bin_frekuensi(n, fs, satu_sisi=True)
        amps = dft_lib.spektrum_amplitudo(X)
        puncak = dft_lib.ekstrak_puncak_frekuensi(freqs, amps, jumlah_puncak=2, f_min=50.0)
        self.assertEqual(len(puncak), 2)
        self.assertAlmostEqual(puncak[0]["frekuensi_hz"], 200.0, places=9)
        self.assertAlmostEqual(puncak[1]["frekuensi_hz"], 550.0, places=9)

    def test_error_handling_input_kosong_dan_tidak_valid(self) -> None:
        """Memastikan masukan kosong atau parameter ilegal memicu ValueError."""
        with self.assertRaises(ValueError):
            dft_lib.dft_manual([])
        with self.assertRaises(ValueError):
            dft_lib.idft_manual([])
        with self.assertRaises(ValueError):
            dft_lib.dft_matrix([])
        with self.assertRaises(ValueError):
            dft_lib.resolusi_frekuensi(0, 8000.0)
        with self.assertRaises(ValueError):
            dft_lib.frekuensi_nyquist(-100.0)
        with self.assertRaises(ValueError):
            dft_lib.ekstrak_segmen_aktif([], panjang_segmen=64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
