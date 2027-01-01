"""
Unit Test Mandiri untuk Library Short-Time Fourier Transform (STFT).

Pengujian ini memverifikasi kebenaran matematis seluruh komponen di dalam
``LIBRARY - (Short-Time Fourier Transform) Math Library.py`` menggunakan
``unittest`` standar Python, mencakup:
1. Sifat simetri dan titik ujung jendela Hamming, Hann, dan Rectangular.
2. Akurasi algoritma Cooley-Tukey Radix-2 FFT/IFFT terhadap DFT langsung.
3. Kemampuan STFT melokalisasi perubahan frekuensi sinyal non-stasioner 2-segmen
   (200 Hz diikuti 600 Hz) pada interval waktu yang tepat.
4. Rekonstruksi sempurna STFT -> ISTFT (Weighted Overlap-Add) dengan galat
   interior < 1e-10.
5. Estimasi frekuensi dasar (f0) sub-bin dengan interpolasi parabola dan
   pemetaan notasi nada standar A4 = 440 Hz.
6. Validasi pengecualian (ValueError) untuk masukan tidak sah.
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

stft_lib = importlib.import_module("LIBRARY - (Short-Time Fourier Transform) Math Library")


class TestSTFTMathLibrary(unittest.TestCase):
    """Kumpulan pengujian unit untuk seluruh fungsi matematis STFT mandiri."""

    def test_window_symmetry_and_endpoints(self) -> None:
        """Menguji simetri dan nilai batas fungsi jendela Hamming, Hann, dan Rectangular."""
        m_odd = 65
        w_hamming = stft_lib.hamming_window(m_odd)
        w_hann = stft_lib.hann_window(m_odd)
        w_rect = stft_lib.rectangular_window(m_odd)

        # Uji simetri w[n] = w[M - 1 - n]
        self.assertTrue(np.allclose(w_hamming, w_hamming[::-1], atol=1e-14))
        self.assertTrue(np.allclose(w_hann, w_hann[::-1], atol=1e-14))
        self.assertTrue(np.allclose(w_rect, np.ones(m_odd), atol=1e-15))

        # Uji nilai ujung dan puncak tengah: Hamming ujung 0.08, Hann ujung 0.0, puncak 1.0
        self.assertAlmostEqual(float(w_hamming[0]), 0.08, places=12)
        self.assertAlmostEqual(float(w_hamming[-1]), 0.08, places=12)
        self.assertAlmostEqual(float(w_hamming[m_odd // 2]), 1.0, places=12)

        self.assertAlmostEqual(float(w_hann[0]), 0.0, places=12)
        self.assertAlmostEqual(float(w_hann[-1]), 0.0, places=12)
        self.assertAlmostEqual(float(w_hann[m_odd // 2]), 1.0, places=12)

    def test_radix2_fft_and_ifft_against_direct_dft(self) -> None:
        """Menguji ketelitian Cooley-Tukey Radix-2 FFT/IFFT terhadap rumus DFT langsung."""
        rng = np.random.default_rng(2025)
        for n_len in (16, 64, 128):
            x = rng.normal(0.0, 1.0, size=n_len)
            spec_dft = stft_lib.dft_direct(x)
            spec_fft = stft_lib.fft_radix2(x)
            max_err_fft = float(np.max(np.abs(spec_fft - spec_dft)))
            self.assertLess(max_err_fft, 1e-11)

            x_rec = np.real(stft_lib.ifft_radix2(spec_fft))
            max_err_ifft = float(np.max(np.abs(x_rec - x)))
            self.assertLess(max_err_ifft, 1e-12)

        # Uji mode batch 2D (beberapa frame sekaligus)
        batch = rng.normal(0.0, 1.0, size=(5, 64))
        batch_fft = stft_lib.fft_radix2(batch)
        for row_idx in range(batch.shape[0]):
            expected = stft_lib.dft_direct(batch[row_idx])
            self.assertLess(float(np.max(np.abs(batch_fft[row_idx] - expected))), 1e-11)

    def test_stft_nonstationary_two_segment_detection(self) -> None:
        """Menguji STFT mendeteksi perubahan frekuensi 200 Hz -> 600 Hz pada waktu yang tepat."""
        fs = 4096.0
        duration = 1.0
        t = np.arange(int(fs * duration), dtype=np.float64) / fs
        sig = np.where(
            t < 0.5,
            np.sin(2.0 * np.pi * 200.0 * t),
            np.sin(2.0 * np.pi * 600.0 * t),
        )

        freqs, times, z_mat = stft_lib.stft(
            sig,
            fs=fs,
            frame_length=256,
            hop_size=64,
            window_type="hamming",
            n_fft=1024,
        )
        mag = np.abs(z_mat)

        # Frame pada interval awal [0.08s, 0.40s] harus didominasi 200 Hz
        early_frames = np.where((times >= 0.08) & (times <= 0.40))[0]
        self.assertGreater(early_frames.size, 0)
        for m in early_frames:
            dom_freq = float(freqs[int(np.argmax(mag[:, m]))])
            self.assertAlmostEqual(dom_freq, 200.0, delta=6.0)

        # Frame pada interval akhir [0.60s, 0.92s] harus didominasi 600 Hz
        late_frames = np.where((times >= 0.60) & (times <= 0.92))[0]
        self.assertGreater(late_frames.size, 0)
        for m in late_frames:
            dom_freq = float(freqs[int(np.argmax(mag[:, m]))])
            self.assertAlmostEqual(dom_freq, 600.0, delta=6.0)

    def test_stft_istft_perfect_reconstruction(self) -> None:
        """Menguji rekonstruksi sempurna STFT -> ISTFT pada interior sinyal (< 1e-10)."""
        fs = 4096.0
        n_samples = 4096
        t = np.arange(n_samples, dtype=np.float64) / fs
        sig = (
            0.9 * np.sin(2.0 * np.pi * 180.0 * t)
            + 0.45 * np.cos(2.0 * np.pi * 515.0 * t + 0.7)
            + 0.25 * np.sin(2.0 * np.pi * (200.0 * t + 300.0 * t * t))
        )

        frame_length = 256
        hop_size = 64
        n_fft = 512

        for win_name in ("hamming", "hann", "rectangular"):
            cola_info = stft_lib.check_cola_condition(
                stft_lib.get_window(win_name, frame_length), hop_size
            )
            self.assertTrue(cola_info["is_nola"])

            _, _, z_mat = stft_lib.stft(
                sig,
                fs=fs,
                frame_length=frame_length,
                hop_size=hop_size,
                window_type=win_name,
                n_fft=n_fft,
                center=False,
            )
            rec = stft_lib.istft(
                z_mat,
                frame_length=frame_length,
                hop_size=hop_size,
                window_type=win_name,
                n_fft=n_fft,
                original_length=n_samples,
                center=False,
            )

            # Interior sinyal [M, L - M] harus direkonstruksi hingga ketelitian mesin (< 1e-10)
            interior_err = float(np.max(np.abs(rec[frame_length:-frame_length] - sig[frame_length:-frame_length])))
            self.assertLess(interior_err, 1e-10)

            # Mode center=True harus merekonstruksi seluruh rentang [0, L) (< 1e-10)
            _, _, z_center = stft_lib.stft(
                sig,
                fs=fs,
                frame_length=frame_length,
                hop_size=hop_size,
                window_type=win_name,
                n_fft=n_fft,
                center=True,
            )
            rec_center = stft_lib.istft(
                z_center,
                frame_length=frame_length,
                hop_size=hop_size,
                window_type=win_name,
                n_fft=n_fft,
                original_length=n_samples,
                center=True,
            )
            full_err = float(np.max(np.abs(rec_center - sig)))
            self.assertLess(full_err, 1e-10)

    def test_fundamental_frequency_parabolic_and_pitch_mapping(self) -> None:
        """Menguji estimasi frekuensi dasar sub-bin dan pemetaan notasi nada standar."""
        fs = 16000.0
        t = np.arange(int(fs * 1.0), dtype=np.float64) / fs
        target_f0 = 470.53  # Sengaja berada di antara dua bin FFT
        envelope = (1.0 - np.exp(-t / 0.004)) * np.exp(-t / 0.25)
        sig = envelope * (
            np.sin(2.0 * np.pi * target_f0 * t)
            + 0.18 * np.sin(2.0 * np.pi * 2.0 * target_f0 * t)
        )

        res = stft_lib.estimate_fundamental_frequency(
            sig,
            fs=fs,
            frame_length=2048,
            hop_size=512,
            window_type="hamming",
            n_fft=8192,
            use_parabolic=True,
        )
        self.assertAlmostEqual(res["f0_hz"], target_f0, delta=0.25)

        note_a4 = stft_lib.frequency_to_note(440.0)
        self.assertEqual(note_a4["note"], "A4")
        self.assertAlmostEqual(note_a4["cents_deviation"], 0.0, places=9)

        note_a4s = stft_lib.frequency_to_note(466.16)
        self.assertEqual(note_a4s["note"], "A#4")
        self.assertAlmostEqual(stft_lib.note_to_frequency("A#4"), 466.16376, places=4)

        err_pct, acc_pct = stft_lib.calculate_frequency_error(470.53, 466.16)
        self.assertAlmostEqual(err_pct, 0.937446, places=4)
        self.assertAlmostEqual(acc_pct, 100.0 - err_pct, places=9)

    def test_power_db_and_resolution_helpers(self) -> None:
        """Menguji perhitungan spektrogram daya, desibel, dan metrik resolusi waktu-frekuensi."""
        z = np.array([[3.0 + 4.0j, 0.0 + 1.0j]], dtype=np.complex128)
        pwr = stft_lib.power_spectrogram(z)
        self.assertAlmostEqual(float(pwr[0, 0]), 25.0, places=12)
        self.assertAlmostEqual(float(pwr[0, 1]), 1.0, places=12)

        db = stft_lib.magnitude_db(z, eps=0.0)
        self.assertAlmostEqual(float(db[0, 0]), 20.0 * math.log10(5.0), places=10)
        self.assertAlmostEqual(float(db[0, 1]), 0.0, places=10)

        res_info = stft_lib.time_frequency_resolution(fs=16000.0, frame_length=2048, n_fft=8192)
        self.assertAlmostEqual(res_info["delta_t_s"], 0.128, places=12)
        self.assertAlmostEqual(res_info["delta_f_hz"], 7.8125, places=12)
        self.assertAlmostEqual(res_info["bin_spacing_hz"], 1.953125, places=12)
        self.assertAlmostEqual(res_info["time_freq_product"], 1.0, places=12)

    def test_input_validation_errors(self) -> None:
        """Menguji validasi parameter masukan yang tidak sah."""
        sig = np.ones(128, dtype=np.float64)

        with self.assertRaises(ValueError):
            stft_lib.stft(sig, fs=1000.0, frame_length=64, hop_size=0)
        with self.assertRaises(ValueError):
            stft_lib.stft(sig, fs=1000.0, frame_length=64, hop_size=-16)
        with self.assertRaises(ValueError):
            stft_lib.stft(sig, fs=1000.0, frame_length=256, hop_size=32)
        with self.assertRaises(ValueError):
            stft_lib.stft(sig, fs=0.0, frame_length=64, hop_size=16)
        with self.assertRaises(ValueError):
            stft_lib.stft(sig, fs=1000.0, frame_length=64, hop_size=16, window_type="invalid")
        with self.assertRaises(ValueError):
            stft_lib.fft_radix2(np.ones(100, dtype=np.float64))
        with self.assertRaises(ValueError):
            stft_lib.frame_blocking(sig, frame_length=200, hop_size=32, pad_end=False)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestSTFTMathLibrary)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    print("[PASS] Seluruh unit test Short-Time Fourier Transform Math Library (Python) lulus.")
