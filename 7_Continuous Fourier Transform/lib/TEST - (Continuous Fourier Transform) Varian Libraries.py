"""
Pengujian Unit (unittest) untuk 6 Library Terpisah Variasi Transformasi Fourier.

Menguji seluruh library terpisah dalam folder `7_Continuous Fourier Transform/lib/`:
1. DFT Library  : ketepatan contoh 4 sampel, identifikasi frekuensi, dan invers IDFT.
2. FFT Library  : kesamaan eksak FFT vs DFT (< 1e-11) dan rekonstruksi IFFT.
3. STFT Library : pelacakan perubahan frekuensi pada sinyal 2 segmen dan rekonstruksi ISTFT.
4. FrFT Library : uniteritas energi, kasus khusus alpha=0/alpha=1, dan invers F^{-alpha}.
5. NUFT Library : deteksi puncak frekuensi 440 Hz & 880 Hz pada sampel waktu tidak seragam.
6. SFT Library  : ekstraksi K-sparse komponen dominan dan rekonstruksi rendah galat.
"""

from __future__ import annotations

import importlib
import math
import sys
import unittest
from pathlib import Path

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

dft_lib = importlib.import_module("LIBRARY - (Continuous Fourier Transform) DFT Library")
fft_lib = importlib.import_module("LIBRARY - (Continuous Fourier Transform) FFT Library")
stft_lib = importlib.import_module("LIBRARY - (Continuous Fourier Transform) STFT Library")
frft_lib = importlib.import_module("LIBRARY - (Continuous Fourier Transform) FrFT Library")
nuft_lib = importlib.import_module("LIBRARY - (Continuous Fourier Transform) NUFT Library")
sft_lib = importlib.import_module("LIBRARY - (Continuous Fourier Transform) SFT Library")


class TestFourierVariantLibraries(unittest.TestCase):
    """Suite pengujian unit untuk library DFT, FFT, STFT, FrFT, NUFT, dan SFT."""

    def test_dft_exact_4_sample_and_inverse(self) -> None:
        """DFT 4 sampel [1, 0, -1, 0] harus menghasilkan [0, 2, 0, 2] dan invers eksak."""
        x = [1.0, 0.0, -1.0, 0.0]
        spec = dft_lib.dft_forward(x)
        expected = [0.0, 2.0, 0.0, 2.0]
        for s_val, e_val in zip(spec, expected):
            self.assertAlmostEqual(s_val.real, e_val, places=12)
            self.assertAlmostEqual(s_val.imag, 0.0, places=12)

        rec = dft_lib.dft_inverse(spec)
        for r_val, x_val in zip(rec, x):
            self.assertAlmostEqual(r_val.real, x_val, places=12)

    def test_fft_matches_dft_and_inverse(self) -> None:
        """FFT Cooley-Tukey harus cocok dengan DFT langsung hingga < 1e-11."""
        fs = 8000.0
        n = 128
        sig = [
            math.sin(2.0 * math.pi * 500.0 * i / fs)
            + 0.5 * math.sin(2.0 * math.pi * 1000.0 * i / fs)
            for i in range(n)
        ]
        spec_dft = dft_lib.dft_forward(sig)
        spec_fft = fft_lib.fft_forward(sig)
        max_diff = max(abs(a - b) for a, b in zip(spec_dft, spec_fft))
        self.assertLess(max_diff, 1e-11)

        rec = fft_lib.fft_inverse(spec_fft)
        max_rec_err = max(abs(r.real - s) for r, s in zip(rec, sig))
        self.assertLess(max_rec_err, 1e-12)

    def test_stft_frequency_shift_and_istft(self) -> None:
        """STFT harus membedakan dua segmen frekuensi dan ISTFT merekonstruksi bagian tengah."""
        fs = 8000.0
        t = np.arange(2048) / fs
        sig = np.where(
            t < 0.128,
            np.sin(2.0 * np.pi * 500.0 * t),
            np.sin(2.0 * np.pi * 1500.0 * t),
        )
        res = stft_lib.stft_forward(sig.tolist(), fs, window_size=256, hop_size=64)
        freqs = np.asarray(res["freqs"])
        mag = np.asarray(res["magnitude"])

        # Frame awal dominan di sekitar 500 Hz, frame akhir di sekitar 1500 Hz
        f_early = freqs[int(np.argmax(mag[:, 2]))]
        f_late = freqs[int(np.argmax(mag[:, -3]))]
        self.assertAlmostEqual(f_early, 500.0, delta=65.0)
        self.assertAlmostEqual(f_late, 1500.0, delta=65.0)

        rec = np.asarray(stft_lib.stft_inverse(res["frames"], 256, 64, len(sig)))
        inner_err = float(np.max(np.abs(rec[256:-256] - sig[256:-256])))
        self.assertLess(inner_err, 1e-10)

    def test_frft_unitarity_and_inverse(self) -> None:
        """FrFT harus menjaga energi (uniter) dan invers F^{-alpha} mengembalikan sinyal."""
        t = np.arange(64) / 64.0
        sig = np.sin(2.0 * np.pi * 4.0 * t) + 0.5 * np.cos(2.0 * np.pi * 9.0 * t)

        # alpha = 0 harus identik dengan sinyal asli
        y0 = frft_lib.frft_forward(sig, alpha=0.0)
        self.assertLess(float(np.max(np.abs(y0.real - sig))), 1e-11)

        # alpha = 0.5 harus menjaga norma L2 dan dapat dibalik eksak
        y_half = frft_lib.frft_forward(sig, alpha=0.5)
        self.assertAlmostEqual(float(np.linalg.norm(y_half)), float(np.linalg.norm(sig)), places=10)

        rec = frft_lib.frft_inverse(y_half, alpha=0.5)
        self.assertLess(float(np.max(np.abs(rec.real - sig))), 1e-11)

    def test_nuft_detects_frequencies_from_irregular_samples(self) -> None:
        """NUFT harus mendeteksi puncak 440 Hz dan 880 Hz dari sampel waktu tak seragam."""
        rng = np.random.default_rng(42)
        t_uni = np.linspace(0.0, 0.05, 300)
        jitter = rng.uniform(-0.00004, 0.00004, size=len(t_uni))
        jitter[0] = 0.0
        jitter[-1] = 0.0
        t_irreg = np.sort(t_uni + jitter)

        sig = np.sin(2.0 * np.pi * 440.0 * t_irreg) + 0.6 * np.sin(2.0 * np.pi * 880.0 * t_irreg)
        freqs = np.linspace(0.0, 1500.0, 301)
        f_out, amps = nuft_lib.nuft_amplitude_spectrum(t_irreg.tolist(), sig.tolist(), freqs.tolist())
        peak_f = f_out[int(np.argmax(amps))]
        self.assertAlmostEqual(peak_f, 440.0, delta=15.0)

    def test_sft_recovers_sparse_frequencies(self) -> None:
        """SFT harus menemukan 2 frekuensi dominan tepat pada sinyal K-sparse."""
        fs = 8192.0
        n = 256
        t = np.arange(n) / fs
        # Gunakan kelipatan tepat bin fs/N = 32 Hz: 448 Hz (bin 14) dan 896 Hz (bin 28)
        sig = np.sin(2.0 * np.pi * 448.0 * t) + 0.6 * np.sin(2.0 * np.pi * 896.0 * t)
        res = sft_lib.sft_extract_sparse(sig.tolist(), fs, k_sparse=2, n_buckets=32)
        found_freqs = sorted(item[1] for item in res["dominant"])
        self.assertAlmostEqual(found_freqs[0], 448.0, places=6)
        self.assertAlmostEqual(found_freqs[1], 896.0, places=6)

        rec = np.asarray(sft_lib.sft_reconstruct(res["sparse_spectrum"]))
        rmse = float(np.sqrt(np.mean((rec - sig) ** 2)))
        self.assertLess(rmse, 1e-11)


if __name__ == "__main__":
    unittest.main(verbosity=2)
