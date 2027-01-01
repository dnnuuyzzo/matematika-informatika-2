"""
Unit Test untuk Library Matematis Mandiri Fast Fourier Transform (FFT).

Pengujian ini memverifikasi:
1. Kesetaraan matematis semua varian FFT mandiri (rekursif, iteratif in-place,
   butterfly tervektorisasi) terhadap DFT langsung O(N^2) dengan galat < 1e-10.
2. Rekonstruksi sempurna IFFT(FFT(x)) == x untuk seluruh varian metode.
3. Kekekalan energi Teorema Parseval pada hasil FFT.
4. Efektivitas penghilangan noise spektral (Hard & Soft Thresholding) dalam
   meningkatkan SNR dan korelasi Pearson pada sinyal berderau.
5. Validasi panjang sinyal bukan pangkat dua, bit-reversal, dan zero-padding.

RUMUS MATEMATIS YANG DIVERIFIKASI:
- X[k] = E[k] + W_N^k * O[k],   X[k + N/2] = E[k] - W_N^k * O[k]
- x[n] = (1 / N) * conj(FFT(conj(X[k])))
- sum |x[n]|^2 == (1 / N) * sum |X[k]|^2
- SNR_akhir > SNR_awal untuk sinyal nada/ucapan berderau
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np


def _muat_library_fft():
    """Memuat modul LIBRARY - (Fast Fourier Transform) Math Library.py secara dinamis."""
    path_lib = (
        Path(__file__).resolve().parent
        / "LIBRARY - (Fast Fourier Transform) Math Library.py"
    )
    spec = importlib.util.spec_from_file_location("fft_math_lib", path_lib)
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuat modul dari {path_lib}")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


fft_lib = _muat_library_fft()


class TestFastFourierTransformMathLibrary(unittest.TestCase):
    """Kumpulan pengujian unit untuk memvalidasi library FFT Cooley-Tukey Radix-2."""

    def test_kesetaraan_semua_varian_fft_vs_dft_naive(self) -> None:
        """FFT rekursif, iteratif, dan tervektorisasi harus identik dengan DFT naive (< 1e-10)."""
        rng = np.random.default_rng(42)
        for n in (8, 32, 128):
            x_np = rng.standard_normal(n) + 0.5j * rng.standard_normal(n)
            x_list = x_np.tolist()

            ref_dft = np.asarray(fft_lib.dft_naive(x_list), dtype=np.complex128)
            res_rec = np.asarray(fft_lib.fft_radix2_recursive(x_list), dtype=np.complex128)
            res_itr = np.asarray(fft_lib.fft_radix2_iterative(x_list), dtype=np.complex128)
            res_vec = fft_lib.fft_radix2_vectorized(x_np)

            self.assertLess(float(np.max(np.abs(res_rec - ref_dft))), 1e-10)
            self.assertLess(float(np.max(np.abs(res_itr - ref_dft))), 1e-10)
            self.assertLess(float(np.max(np.abs(res_vec - ref_dft))), 1e-10)

    def test_rekonstruksi_ifft_sempurna(self) -> None:
        """IFFT(FFT(x)) harus mengembalikan sinyal asli dengan galat < 1e-10 pada semua varian."""
        rng = np.random.default_rng(7)
        x = rng.standard_normal(64)

        for metode in ("recursive", "iterative", "vectorized"):
            if metode == "recursive":
                X = fft_lib.fft_radix2_recursive(x.tolist())
            elif metode == "iterative":
                X = fft_lib.fft_radix2_iterative(x.tolist())
            else:
                X = fft_lib.fft_radix2_vectorized(x)

            x_rek = np.asarray(fft_lib.ifft_radix2(X, metode=metode), dtype=np.complex128)
            galat_re = float(np.max(np.abs(x - x_rek.real)))
            galat_im = float(np.max(np.abs(x_rek.imag)))
            self.assertLess(galat_re, 1e-10)
            self.assertLess(galat_im, 1e-10)

    def test_teorema_parseval_fft(self) -> None:
        """Energi domain waktu harus sama dengan (1/N) * energi domain frekuensi."""
        rng = np.random.default_rng(101)
        x = rng.standard_normal(256)
        X = fft_lib.fft_radix2_vectorized(x)
        cek = fft_lib.verifikasi_parseval(x, X, tol=1e-10)
        self.assertTrue(cek["valid"])
        self.assertLess(cek["selisih_absolut"], 1e-10)

    def test_denoising_meningkatkan_snr_hard_dan_soft(self) -> None:
        """Penghilangan noise spektral harus meningkatkan SNR dan korelasi secara signifikan."""
        rng = np.random.default_rng(2025)
        n = 1024
        fs = 1024.0
        t = np.arange(n) / fs
        sinyal_asli = (
            1.0 * np.sin(2.0 * np.pi * 60.0 * t)
            + 0.6 * np.cos(2.0 * np.pi * 150.0 * t)
            + 0.4 * np.sin(2.0 * np.pi * 240.0 * t)
        )
        noise = 0.45 * rng.standard_normal(n)
        sinyal_berderau = sinyal_asli + noise

        for mode in ("hard", "soft"):
            hasil = fft_lib.denoise_spektral_fft(
                sinyal_berderau, faktor_gamma=2.0, mode=mode, metode_fft="vectorized"
            )
            metrik = fft_lib.evaluasi_denoising(
                sinyal_asli, sinyal_berderau, hasil["sinyal_bersih"]
            )
            self.assertGreater(metrik["delta_snr_db"], 4.0)
            self.assertGreater(metrik["korelasi_akhir"], metrik["korelasi_awal"])
            self.assertLess(metrik["mse_akhir"], metrik["mse_awal"])

    def test_validasi_panjang_bukan_pangkat_dua_dan_padding(self) -> None:
        """Panjang bukan 2^m harus memicu ValueError jika pad=False dan sukses jika pad=True."""
        x_non_p2 = [1.0, 2.0, 3.0, 4.0, 5.0]
        with self.assertRaises(ValueError):
            fft_lib.fft_radix2_recursive(x_non_p2, pad=False)
        with self.assertRaises(ValueError):
            fft_lib.fft_radix2_iterative(x_non_p2, pad=False)
        with self.assertRaises(ValueError):
            fft_lib.fft_radix2_vectorized(x_non_p2, pad=False)

        # Dengan pad=True, panjang otomatis dipad menjadi 8
        X_pad = fft_lib.fft_radix2_vectorized(x_non_p2, pad=True)
        self.assertEqual(X_pad.size, 8)
        ref = np.asarray(fft_lib.dft_naive(x_non_p2 + [0.0, 0.0, 0.0]), dtype=np.complex128)
        self.assertLess(float(np.max(np.abs(X_pad - ref))), 1e-11)

        with self.assertRaises(ValueError):
            fft_lib.fft_radix2_vectorized([])
        with self.assertRaises(ValueError):
            fft_lib.denoise_spektral_fft(x_non_p2, mode="tidak_valid")

    def test_bit_reversal_dan_next_power_of_two(self) -> None:
        """Memverifikasi urutan permutasi bit-reversal untuk N=8 dan next_power_of_two."""
        urutan = [0, 1, 2, 3, 4, 5, 6, 7]
        perm = [int(v.real) for v in fft_lib.bit_reversal_permutation(urutan)]
        self.assertEqual(perm, [0, 4, 2, 6, 1, 5, 3, 7])
        self.assertEqual(fft_lib.next_power_of_two(1), 1)
        self.assertEqual(fft_lib.next_power_of_two(5), 8)
        self.assertEqual(fft_lib.next_power_of_two(64), 64)
        self.assertTrue(fft_lib.is_power_of_two(1024))
        self.assertFalse(fft_lib.is_power_of_two(1000))


if __name__ == "__main__":
    unittest.main(verbosity=2)
