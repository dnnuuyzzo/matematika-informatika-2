from __future__ import annotations
import numpy as np


def _fourier_coeffs(x: np.ndarray, t: np.ndarray, f0: float, n_harmonics: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimasi koefisien Fourier diskrit via least-squares/proyeksi ortogonal."""
    dt = t[1] - t[0]
    period = 1.0 / f0
    # Gunakan tepat satu atau beberapa periode penuh jika memungkinkan
    n_period = max(1, int(round(period / dt)))
    x_seg = x[:n_period]
    t_seg = t[:n_period]

    a0 = (2.0 / period) * np.trapezoid(x_seg, t_seg)
    ak = np.zeros(n_harmonics, dtype=np.float64)
    bk = np.zeros(n_harmonics, dtype=np.float64)

    for k in range(1, n_harmonics + 1):
        w = 2.0 * np.pi * k * f0
        ak[k - 1] = (2.0 / period) * np.trapezoid(x_seg * np.cos(w * t_seg), t_seg)
        bk[k - 1] = (2.0 / period) * np.trapezoid(x_seg * np.sin(w * t_seg), t_seg)
    return a0, ak, bk


def reconstruct_fourier(
    x: np.ndarray,
    t: np.ndarray,
    f0: float,
    fs: float,
    n_harmonics: int,
    f_min: float = 20.0,
    f_max: float = 20_000.0,
    include_dc: bool = True,
    window_mode: str = "none",  # "none" | "lanczos" | "hann"
) -> np.ndarray:
    """Hampiran deret Fourier berhingga dengan batas pendengaran & opsi windowing."""
    max_k_hearing = int(np.floor(f_max / f0))
    max_k_nyquist = int(np.floor((0.49 * fs) / f0))
    k_eff = max(0, min(n_harmonics, max_k_hearing, max_k_nyquist))

    a0, ak, bk = _fourier_coeffs(x, t, f0, max(1, k_eff))
    q = np.full_like(x, 0.5 * a0 if include_dc else 0.0, dtype=np.float64)

    for k in range(1, k_eff + 1):
        freq = k * f0
        if freq < f_min or freq > f_max:
            continue
        if window_mode == "lanczos":
            arg = np.pi * k / (n_harmonics + 1)
            sigma = np.sinc(arg / np.pi) if arg != 0 else 1.0
        elif window_mode == "hann":
            sigma = 0.5 * (1.0 + np.cos(np.pi * k / (n_harmonics + 1)))
        else:
            sigma = 1.0

        w = 2.0 * np.pi * freq
        q += sigma * (ak[k - 1] * np.cos(w * t) + bk[k - 1] * np.sin(w * t))
    return q


def reconstruct_fft_bandlimited(
    x: np.ndarray,
    fs: float,
    f_min: float = 20.0,
    f_max: float = 20_000.0,
) -> np.ndarray:
    """Baseline pembanding: pemfilteran pita frekuensi via FFT/IFFT."""
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    spec = np.fft.rfft(x)
    mask = (freqs >= f_min) & (freqs <= f_max)
    spec_filtered = np.where(mask, spec, 0.0)
    return np.fft.irfft(spec_filtered, n=len(x))


def reconstruct_sparse_top_k(
    x: np.ndarray,
    t: np.ndarray,
    f0: float,
    fs: float,
    top_k: int,
    max_candidates: int = 40,
    f_max: float = 20_000.0,
) -> np.ndarray:
    """Eksperimen pembanding: seleksi sparse harmonik dengan energi terbesar."""
    max_k = min(max_candidates, int(np.floor(min(f_max, 0.49 * fs) / f0)))
    if max_k < 1:
        return np.zeros_like(x)

    a0, ak, bk = _fourier_coeffs(x, t, f0, max_k)
    energies = ak**2 + bk**2
    order = np.argsort(energies)[::-1][: min(top_k, max_k)]

    q = np.full_like(x, 0.5 * a0, dtype=np.float64)
    for idx in order:
        k = idx + 1
        w = 2.0 * np.pi * k * f0
        q += ak[idx] * np.cos(w * t) + bk[idx] * np.sin(w * t)
    return q