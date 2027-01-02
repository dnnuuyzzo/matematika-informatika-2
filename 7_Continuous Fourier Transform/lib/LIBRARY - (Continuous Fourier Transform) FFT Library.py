"""
Library Matematis Mandiri: Fast Fourier Transform (FFT Cooley-Tukey Radix-2).

Modul ini menyediakan implementasi mandiri algoritma Cooley-Tukey Radix-2 untuk
FFT maju dan IFFT invers berorde kompleksitas O(N log N), termasuk padding
otomatis ke pangkat dua bila diperlukan.

RUMUS MATEMATIS:
1. Pemecahan genap-ganjil Cooley-Tukey (N = 2^m):
       X[k]       = E[k] + W_N^k * O[k]
       X[k + N/2] = E[k] - W_N^k * O[k],   k = 0..(N/2 - 1)
   dengan faktor twiddle W_N^k = exp(-i * 2 * pi * k / N).
2. Inverse FFT (melalui konjugat kompleks):
       x[n] = (1 / N) * conj(FFT(conj(X))[n])
"""

from __future__ import annotations

import cmath
import math
from typing import List, Sequence, Tuple, Union

ComplexLike = Union[int, float, complex]


def _next_power_of_two(n: int) -> int:
    """Mengembalikan bilangan pangkat dua terkecil >= n."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _fft_radix2_core(data: List[complex]) -> List[complex]:
    """Inti iteratif Cooley-Tukey Radix-2 dengan permutasi bit-reversal."""
    n = len(data)
    if n <= 1:
        return data[:]

    # Permutasi indeks bit-reversal
    bits = n.bit_length() - 1
    out = [0j] * n
    for i in range(n):
        rev = int(f"{i:0{bits}b}"[::-1], 2)
        out[rev] = data[i]

    # Tahapan butterfly dari ukuran 2 sampai N
    size = 2
    while size <= n:
        half = size // 2
        angle_step = -2.0 * math.pi / size
        w_step = cmath.exp(complex(0.0, angle_step))
        for start in range(0, n, size):
            w = 1.0 + 0j
            for k in range(half):
                even_val = out[start + k]
                odd_val = w * out[start + k + half]
                out[start + k] = even_val + odd_val
                out[start + k + half] = even_val - odd_val
                w *= w_step
        size *= 2
    return out


def fft_forward(samples: Sequence[ComplexLike], pad_to_pow2: bool = True) -> List[complex]:
    """Menghitung Forward FFT Cooley-Tukey Radix-2 secara mandiri."""
    n_orig = len(samples)
    if n_orig == 0:
        raise ValueError("Barisan sampel tidak boleh kosong.")

    n_target = _next_power_of_two(n_orig)
    if n_target != n_orig and not pad_to_pow2:
        raise ValueError(f"Panjang sinyal {n_orig} bukan pangkat dua.")

    buf = [complex(v) for v in samples] + [0j] * (n_target - n_orig)
    return _fft_radix2_core(buf)


def fft_inverse(spectrum: Sequence[ComplexLike]) -> List[complex]:
    """Menghitung Inverse FFT Cooley-Tukey Radix-2 memakai sifat konjugat."""
    n = len(spectrum)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("Panjang spektrum IFFT harus berupa pangkat dua positif.")

    conj_in = [complex(v).conjugate() for v in spectrum]
    transformed = _fft_radix2_core(conj_in)
    return [val.conjugate() / n for val in transformed]


def one_sided_spectrum(
    spectrum: Sequence[ComplexLike], sample_rate: float
) -> Tuple[List[float], List[float]]:
    """Mengembalikan frekuensi positif dan magnitudo ternormalisasi satu sisi."""
    if sample_rate <= 0.0:
        raise ValueError("sample_rate harus bernilai positif.")
    n = len(spectrum)
    half = n // 2 + 1
    freqs = [(k * sample_rate) / n for k in range(half)]
    mags = []
    for k in range(half):
        scale = 1.0 / n if (k == 0 or k == half - 1) else 2.0 / n
        mags.append(abs(complex(spectrum[k])) * scale)
    return freqs, mags
