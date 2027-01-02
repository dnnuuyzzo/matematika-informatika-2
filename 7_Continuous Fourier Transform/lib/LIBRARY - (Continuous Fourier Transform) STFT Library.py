"""
Library Matematis Mandiri: Short-Time Fourier Transform (STFT).

Modul ini menyediakan implementasi mandiri dari nol untuk jendela Hann,
STFT maju berbasis FFT Radix-2 per bingkai, dan ISTFT metode overlap-add.

RUMUS MATEMATIS:
1. Fungsi Jendela Hann sepanjang L sampel:
       w[n] = 0.5 * (1 - cos(2 * pi * n / L)),   n = 0..L-1
2. Forward STFT dengan langkah geser hop H:
       S[m, k] = sum_{n=0}^{L-1} x[m*H + n] * w[n] * exp(-i * 2 * pi * k * n / L)
3. Inverse STFT Overlap-Add (COLA):
       x_hat[n] = (sum_m w[n - m*H] * x_m[n - m*H]) / (sum_m w[n - m*H]^2)
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

fft_lib = importlib.import_module("LIBRARY - (Continuous Fourier Transform) FFT Library")


def hann_window(window_size: int) -> List[float]:
    """Menghasilkan bobot jendela Hann periodik sepanjang window_size."""
    if window_size < 4 or (window_size & (window_size - 1)) != 0:
        raise ValueError("window_size harus pangkat dua >= 4.")
    return [0.5 * (1.0 - math.cos(2.0 * math.pi * n / window_size)) for n in range(window_size)]


def stft_forward(
    samples: Sequence[float],
    sample_rate: float,
    window_size: int = 256,
    hop_size: int = 64,
) -> Dict[str, object]:
    """Menghitung matriks spektrogram STFT dari sinyal 1D secara mandiri."""
    if sample_rate <= 0.0:
        raise ValueError("sample_rate harus bernilai positif.")
    if hop_size <= 0 or hop_size > window_size:
        raise ValueError("hop_size harus pada rentang (0, window_size].")
    if len(samples) < window_size:
        raise ValueError("Panjang sinyal harus >= window_size.")

    win = hann_window(window_size)
    n_frames = 1 + (len(samples) - window_size) // hop_size
    half_bins = window_size // 2 + 1

    times: List[float] = []
    freqs = [(k * sample_rate) / window_size for k in range(half_bins)]
    complex_frames: List[List[complex]] = []
    magnitude_matrix: List[List[float]] = []

    for m in range(n_frames):
        start = m * hop_size
        frame = [float(samples[start + n]) * win[n] for n in range(window_size)]
        spec_full = fft_lib.fft_forward(frame, pad_to_pow2=False)
        complex_frames.append(spec_full)
        mag_half = [abs(spec_full[k]) / (0.5 * window_size) for k in range(half_bins)]
        magnitude_matrix.append(mag_half)
        times.append((start + 0.5 * window_size) / sample_rate)

    # Susun matriks magnitudo berorientasi [frekuensi][waktu] agar siap di-plot
    mag_ft = [
        [magnitude_matrix[m][k] for m in range(n_frames)]
        for k in range(half_bins)
    ]
    return {
        "times": times,
        "freqs": freqs,
        "magnitude": mag_ft,
        "frames": complex_frames,
        "window_size": window_size,
        "hop_size": hop_size,
    }


def stft_inverse(
    frames: Sequence[Sequence[complex]],
    window_size: int,
    hop_size: int,
    signal_length: int,
) -> List[float]:
    """Merekonstruksi sinyal domain waktu dari bingkai STFT via overlap-add."""
    win = hann_window(window_size)
    num = [0.0] * signal_length
    den = [0.0] * signal_length

    for m, spec_full in enumerate(frames):
        start = m * hop_size
        seg = fft_lib.fft_inverse(spec_full)
        for n in range(window_size):
            idx = start + n
            if idx < signal_length:
                num[idx] += seg[n].real * win[n]
                den[idx] += win[n] * win[n]

    return [num[i] / den[i] if den[i] > 1e-12 else 0.0 for i in range(signal_length)]
