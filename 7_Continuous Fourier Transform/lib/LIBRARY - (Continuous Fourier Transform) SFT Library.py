"""
Library Matematis Mandiri: Sparse Fourier Transform (SFT).

Modul ini menyediakan implementasi mandiri Sparse Fourier Transform berbasis
hashing spektrum ke B ember (buckets) berorde O(B log B + K log N) dengan
pergeseran waktu untuk estimasi lokasi frekuensi dominan dan rekonstruksi
sinyal K-sparse.

RUMUS MATEMATIS:
1. Subsampling ke B ember (B membagi N):
       y_b[j] = x[j * (N / B) + shift],   j = 0..B-1
   Spektrum ember Y_b[r] menampung superposisi frekuensi k yang kongruen r (mod B).
2. Deteksi fase selisih antar-shift untuk melokalisasi indeks frekuensi k:
       R[r] = Y_{shift=1}[r] / Y_{shift=0}[r] ~= exp(i * 2 * pi * k / N)
       k_est = round((N / (2 * pi)) * angle(R[r])) mod N
3. Rekonstruksi sinyal K-sparse dari himpunan dukungan S (|S| = K):
       x_hat[n] = (1 / N) * sum_{k in S} X[k] * exp(+i * 2 * pi * k * n / N)
"""

from __future__ import annotations

import cmath
import importlib
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

fft_lib = importlib.import_module("LIBRARY - (Continuous Fourier Transform) FFT Library")


def sft_extract_sparse(
    samples: Sequence[float],
    sample_rate: float,
    k_sparse: int = 4,
    n_buckets: int = 32,
) -> Dict[str, object]:
    """
    Mengekstrak k_sparse komponen frekuensi dominan menggunakan hashing ember SFT.

    Mengembalikan daftar pasangan (indeks_k, frekuensi_hz, koefisien_kompleks)
    serta vektor spektrum sparse penuh berukuran N untuk rekonstruksi.
    """
    n = len(samples)
    if n < 8 or (n & (n - 1)) != 0:
        raise ValueError("Panjang sinyal SFT harus pangkat dua >= 8.")
    if sample_rate <= 0.0:
        raise ValueError("sample_rate harus bernilai positif.")
    if k_sparse < 1 or k_sparse > n // 2:
        raise ValueError("k_sparse harus pada rentang [1, N/2].")
    if n_buckets < 4 or (n_buckets & (n_buckets - 1)) != 0 or n_buckets > n:
        raise ValueError("n_buckets harus pangkat dua pada [4, N].")

    stride = n // n_buckets
    # Lakukan 2 subsampling tergeser (shift=0 dan shift=1) untuk lokalisasi fase
    sub_0 = [float(samples[(j * stride) % n]) for j in range(n_buckets)]
    sub_1 = [float(samples[(j * stride + 1) % n]) for j in range(n_buckets)]

    spec_0 = fft_lib.fft_forward(sub_0, pad_to_pow2=False)
    spec_1 = fft_lib.fft_forward(sub_1, pad_to_pow2=False)

    # Pilih ember dengan energi tertinggi sebagai kandidat dukungan frekuensi
    ranked_buckets = sorted(range(n_buckets), key=lambda r: abs(spec_0[r]), reverse=True)
    candidate_bins = set()
    for r in ranked_buckets[: min(n_buckets, max(2 * k_sparse + 2, 6))]:
        if abs(spec_0[r]) > 1e-9:
            ratio = spec_1[r] / spec_0[r]
            angle = cmath.phase(ratio)
            if angle < 0.0:
                angle += 2.0 * math.pi
            k_est = int(round((n / (2.0 * math.pi)) * angle)) % n
            # Koreksi agar k_est kongruen terhadap ember r (mod n_buckets)
            k_aligned = (k_est - (k_est - r) % n_buckets) % n
            candidate_bins.add(k_aligned)
            candidate_bins.add((n - k_aligned) % n)

    # Evaluasi eksak koefisien hanya pada himpunan kandidat yang sedikit (O(|S|*N))
    two_pi_over_n = 2.0 * math.pi / n
    coeff_map: Dict[int, complex] = {}
    for k in candidate_bins:
        acc = 0j
        for idx, val in enumerate(samples):
            acc += float(val) * cmath.exp(complex(0.0, -two_pi_over_n * k * idx))
        coeff_map[k] = acc

    # Ambil k_sparse komponen positif terbesar beserta pasangan konjugatnya
    pos_candidates = [k for k in coeff_map if k <= n // 2]
    pos_sorted = sorted(pos_candidates, key=lambda k: abs(coeff_map[k]), reverse=True)[:k_sparse]

    sparse_spectrum = [0j] * n
    dominant: List[Tuple[int, float, complex, float]] = []
    for k in pos_sorted:
        ck = coeff_map[k]
        sparse_spectrum[k] = ck
        if 0 < k < n // 2:
            sparse_spectrum[n - k] = ck.conjugate()
        freq_hz = (k * sample_rate) / n
        scale = 1.0 / n if (k == 0 or k == n // 2) else 2.0 / n
        dominant.append((k, freq_hz, ck, abs(ck) * scale))

    return {
        "dominant": dominant,
        "sparse_spectrum": sparse_spectrum,
        "n_buckets": n_buckets,
        "candidates_checked": len(candidate_bins),
    }


def sft_reconstruct(sparse_spectrum: Sequence[complex]) -> List[float]:
    """Merekonstruksi sinyal domain waktu dari spektrum K-sparse."""
    n = len(sparse_spectrum)
    two_pi_over_n = 2.0 * math.pi / n
    active = [(k, ck) for k, ck in enumerate(sparse_spectrum) if abs(ck) > 1e-12]
    out = []
    for idx in range(n):
        acc = 0j
        for k, ck in active:
            acc += ck * cmath.exp(complex(0.0, two_pi_over_n * k * idx))
        out.append(acc.real / n)
    return out
