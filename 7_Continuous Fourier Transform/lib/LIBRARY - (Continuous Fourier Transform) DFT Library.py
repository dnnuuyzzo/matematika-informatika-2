"""
Library Matematis Mandiri: Discrete Fourier Transform (DFT).

Modul ini menyediakan implementasi mandiri dari nol untuk menghitung DFT maju,
IDFT invers, sumbu frekuensi diskrit, dan spektrum magnitudo satu sisi.

RUMUS MATEMATIS:
1. Forward DFT (kompleksitas O(N^2)):
       X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2 * pi * k * n / N),   k = 0..N-1
2. Inverse DFT (IDFT):
       x[n] = (1 / N) * sum_{k=0}^{N-1} X[k] * exp(+i * 2 * pi * k * n / N),   n = 0..N-1
3. Frekuensi tiap bin (untuk laju sampel f_s):
       f_k = k * f_s / N
"""

from __future__ import annotations

import cmath
import math
from typing import List, Sequence, Tuple, Union

ComplexLike = Union[int, float, complex]


def dft_forward(samples: Sequence[ComplexLike]) -> List[complex]:
    """Menghitung Forward DFT secara langsung dari barisan sampel diskrit."""
    n_len = len(samples)
    if n_len == 0:
        raise ValueError("Barisan sampel tidak boleh kosong.")

    two_pi_over_n = 2.0 * math.pi / n_len
    spectrum: List[complex] = []
    for k in range(n_len):
        acc = 0j
        for n in range(n_len):
            angle = -two_pi_over_n * k * n
            acc += complex(samples[n]) * cmath.exp(complex(0.0, angle))
        spectrum.append(acc)
    return spectrum


def dft_inverse(spectrum: Sequence[ComplexLike]) -> List[complex]:
    """Menghitung Inverse DFT untuk merekonstruksi sinyal ke domain waktu."""
    n_len = len(spectrum)
    if n_len == 0:
        raise ValueError("Spektrum masukan tidak boleh kosong.")

    two_pi_over_n = 2.0 * math.pi / n_len
    reconstructed: List[complex] = []
    for n in range(n_len):
        acc = 0j
        for k in range(n_len):
            angle = two_pi_over_n * k * n
            acc += complex(spectrum[k]) * cmath.exp(complex(0.0, angle))
        reconstructed.append(acc / n_len)
    return reconstructed


def one_sided_spectrum(
    spectrum: Sequence[ComplexLike], sample_rate: float
) -> Tuple[List[float], List[float]]:
    """Mengambil sumbu frekuensi positif dan magnitudo ternormalisasi satu sisi."""
    if sample_rate <= 0.0:
        raise ValueError("sample_rate harus bernilai positif.")
    n_len = len(spectrum)
    if n_len == 0:
        raise ValueError("Spektrum tidak boleh kosong.")

    half = n_len // 2 + 1
    freqs = [(k * sample_rate) / n_len for k in range(half)]
    mags = []
    for k in range(half):
        scale = 1.0 / n_len if (k == 0 or (n_len % 2 == 0 and k == half - 1)) else 2.0 / n_len
        mags.append(abs(complex(spectrum[k])) * scale)
    return freqs, mags
