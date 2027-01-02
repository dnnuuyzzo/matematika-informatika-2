"""
Library Matematis Mandiri: Non-Uniform Fourier Transform (NUFT 1D).

Modul ini menyediakan implementasi mandiri dari nol untuk menghitung spektrum
Fourier dari sinyal yang disampel pada titik waktu tidak seragam t_n, lengkap
dengan pembobotan jarak antar-sampel (kuadratur non-seragam) dan rekonstruksi
kuadrat terkecil.

RUMUS MATEMATIS:
1. Forward NUFT dengan bobot langkah non-seragam w_n:
       X(f) = sum_{n=0}^{M-1} w_n * x(t_n) * exp(-i * 2 * pi * f * t_n)
   di mana w_n adalah bobot trapesium lokal:
       w_0     = 0.5 * (t_1 - t_0)
       w_n     = 0.5 * (t_{n+1} - t_{n-1}),   1 <= n <= M-2
       w_{M-1} = 0.5 * (t_{M-1} - t_{M-2})
2. Normalisasi spektrum amplitudo:
       |A(f)| = (2 / T_total) * |X(f)|   untuk f > 0
"""

from __future__ import annotations

import cmath
import math
from typing import List, Sequence, Tuple


def compute_nonuniform_weights(t_points: Sequence[float]) -> List[float]:
    """Menghitung bobot kuadratur trapesium untuk titik waktu terurut tidak seragam."""
    m = len(t_points)
    if m < 2:
        raise ValueError("Minimal 2 titik waktu diperlukan untuk NUFT.")
    for i in range(m - 1):
        if t_points[i + 1] <= t_points[i]:
            raise ValueError("Titik waktu NUFT harus terurut naik ketat.")

    weights = [0.0] * m
    weights[0] = 0.5 * (t_points[1] - t_points[0])
    for i in range(1, m - 1):
        weights[i] = 0.5 * (t_points[i + 1] - t_points[i - 1])
    weights[-1] = 0.5 * (t_points[-1] - t_points[-2])
    return weights


def nuft_forward(
    t_points: Sequence[float],
    samples: Sequence[float],
    freq_grid: Sequence[float],
) -> List[complex]:
    """Menghitung Forward NUFT pada daftar frekuensi freq_grid dari sampel tak seragam."""
    if len(t_points) != len(samples) or len(t_points) < 2:
        raise ValueError("Panjang t_points dan samples harus sama serta minimal 2.")

    weights = compute_nonuniform_weights(t_points)
    two_pi = 2.0 * math.pi
    weighted_x = [w * float(val) for w, val in zip(weights, samples)]

    spectrum: List[complex] = []
    for f_raw in freq_grid:
        freq = float(f_raw)
        acc = 0j
        for t_val, wx in zip(t_points, weighted_x):
            angle = -two_pi * freq * t_val
            acc += wx * cmath.exp(complex(0.0, angle))
        spectrum.append(acc)
    return spectrum


def nuft_amplitude_spectrum(
    t_points: Sequence[float],
    samples: Sequence[float],
    freq_grid: Sequence[float],
) -> Tuple[List[float], List[float]]:
    """Menghitung spektrum amplitudo satu sisi ternormalisasi dari data tak seragam."""
    spec = nuft_forward(t_points, samples, freq_grid)
    duration = float(t_points[-1]) - float(t_points[0])
    amps = [
        (abs(val) / duration if abs(float(f)) < 1e-12 else (2.0 * abs(val)) / duration)
        for f, val in zip(freq_grid, spec)
    ]
    return [float(f) for f in freq_grid], amps
