"""
Library Matematis Mandiri: Fractional Fourier Transform (FrFT Diskrit).

Modul ini menyediakan implementasi mandiri Discrete Fractional Fourier Transform
(DFrFT) orde pecahan alpha berbasis dekomposisi eigen basis Hermite-Gaussian
diskrit yang memenuhi sifat aditivitas F^{alpha1} F^{alpha2} = F^{alpha1 + alpha2}
dan uniteritas ||F^alpha x|| = ||x||.

RUMUS MATEMATIS:
1. Operator FrFT Diskrit orde alpha:
       F^alpha = V * diag(exp(-i * (pi / 2) * alpha * k)) * V^T
   di mana V adalah matriks vektor eigen ortonormal matriks komutatif S
   yang berkomutasi dengan matriks DFT terpusat F.
2. Kasus khusus:
       alpha = 0   -> operator identitas (domain waktu)
       alpha = 1   -> Transformasi Fourier standar (domain frekuensi)
       alpha = -a  -> invers eksak dari F^a
"""

from __future__ import annotations

import numpy as np


def _build_commuting_matrix_s(n: int) -> np.ndarray:
    """Membangun matriks simetris S yang berkomutasi dengan matriks DFT terpusat."""
    k = np.arange(n, dtype=float)
    diag = -2.0 * np.cos(2.0 * np.pi * k / n)
    mat = np.diag(diag)
    for i in range(n):
        mat[i, (i + 1) % n] = 1.0
        mat[i, (i - 1) % n] = 1.0
    return mat


def _build_even_odd_transform(n: int) -> tuple[np.ndarray, int, int]:
    """Menyusun matriks ortogonal P yang memisahkan ruang vektor genap dan ganjil."""
    n_even = n // 2 + 1
    n_odd = n - n_even
    p_cols = []

    # Basis ortonormal subruang genap (simetris terhadap indeks 0)
    e0 = np.zeros(n, dtype=float)
    e0[0] = 1.0
    p_cols.append(e0)

    half_pairs = (n - 1) // 2
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for k in range(1, half_pairs + 1):
        vec = np.zeros(n, dtype=float)
        vec[k] = inv_sqrt2
        vec[n - k] = inv_sqrt2
        p_cols.append(vec)

    if n % 2 == 0:
        e_mid = np.zeros(n, dtype=float)
        e_mid[n // 2] = 1.0
        p_cols.append(e_mid)

    # Basis ortonormal subruang ganjil (antisimetris terhadap indeks 0)
    for k in range(1, half_pairs + 1):
        vec = np.zeros(n, dtype=float)
        vec[k] = inv_sqrt2
        vec[n - k] = -inv_sqrt2
        p_cols.append(vec)

    p_mat = np.column_stack(p_cols)
    return p_mat, n_even, n_odd


def _hermite_eigenbasis(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Menyusun basis eigen ortonormal V dan indeks orde eigen untuk DFrFT."""
    s_mat = _build_commuting_matrix_s(n)
    p_mat, n_even, n_odd = _build_even_odd_transform(n)

    # Proyeksi ke blok genap (n_even x n_even) dan ganjil (n_odd x n_odd)
    s_block = p_mat.T @ s_mat @ p_mat
    s_even = s_block[:n_even, :n_even]
    s_odd = s_block[n_even:, n_even:]

    vals_e, vecs_e = np.linalg.eigh(s_even)
    vals_o, vecs_o = np.linalg.eigh(s_odd)

    # Urutkan nilai eigen dari terbesar ke terkecil (sesuai orde Hermite-Gaussian)
    ve = p_mat[:, :n_even] @ vecs_e[:, np.argsort(vals_e)[::-1]]
    vo = p_mat[:, n_even:] @ vecs_o[:, np.argsort(vals_o)[::-1]]

    even_orders = [2 * m for m in range(n_even)]
    odd_orders = [2 * m + 1 for m in range(n_odd)]
    if n % 2 == 0:
        even_orders[-1] = n

    v_mat = np.column_stack([ve, vo])
    orders = np.asarray(even_orders + odd_orders, dtype=float)
    return v_mat, orders


def frft_matrix(n: int, alpha: float) -> np.ndarray:
    """Membentuk matriks transformasi FrFT diskrit berukuran N x N untuk orde alpha."""
    if n < 4:
        raise ValueError("Ukuran sinyal FrFT minimal 4 sampel.")
    v_mat, orders = _hermite_eigenbasis(n)
    eigvals = np.exp(-1j * (np.pi / 2.0) * float(alpha) * orders)
    return (v_mat * eigvals) @ v_mat.T


def frft_forward(samples: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Menghitung Fractional Fourier Transform orde alpha dari vektor sinyal 1D."""
    x = np.asarray(samples, dtype=complex)
    if x.ndim != 1 or len(x) < 4:
        raise ValueError("Masukan FrFT harus vektor 1D dengan minimal 4 sampel.")
    # Geser pusat sinyal agar simetris terhadap nol (konvensi FrFT terpusat)
    x_shift = np.fft.fftshift(x)
    op = frft_matrix(len(x), alpha)
    y_shift = op @ x_shift
    return np.fft.ifftshift(y_shift)


def frft_inverse(transformed: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Menghitung invers eksak FrFT orde alpha memakai sifat F^{-alpha}."""
    return frft_forward(transformed, alpha=-float(alpha))
