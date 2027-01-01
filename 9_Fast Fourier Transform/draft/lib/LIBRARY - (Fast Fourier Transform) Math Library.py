import cmath
import math
from typing import Dict, List, Sequence, Tuple
import numpy as np


def dft(x: Sequence[complex] | np.ndarray) -> List[complex]:
    seq = [complex(v) for v in x]
    N = len(seq)
    spectrum: List[complex] = []
    for k in range(N):
        angle_base = -2.0 * math.pi * k / N
        acc = sum(seq[n] * cmath.exp(1j * angle_base * n) for n in range(N))
        spectrum.append(acc)
    return spectrum


def fft(x: Sequence[complex] | np.ndarray) -> List[complex]:
    seq = [complex(v) for v in x]
    N = len(seq)
    if N <= 1:
        return seq
    if N & (N - 1) != 0:
        next_p = 1
        while next_p < N:
            next_p *= 2
        seq.extend([0j] * (next_p - N))
        N = next_p

    even = fft(seq[0::2])
    odd = fft(seq[1::2])
    half = N // 2
    out = [0j] * N
    for k in range(half):
        twiddle = cmath.exp(-2j * math.pi * k / N) * odd[k]
        out[k] = even[k] + twiddle
        out[k + half] = even[k] - twiddle
    return out


_BIT_REV_CACHE: Dict[int, np.ndarray] = {}


def fft_fast(x: np.ndarray, n_fft: int | None = None, inverse: bool = False) -> np.ndarray:
    """Iterative vectorized radix-2 Cooley-Tukey FFT/IFFT."""
    arr = np.asarray(x, dtype=np.complex128)
    n_in = len(arr)
    N = n_fft if n_fft is not None else n_in
    if N & (N - 1) != 0 or N == 0:
        next_p = 1
        while next_p < max(N, 1):
            next_p *= 2
        N = next_p

    buf = np.zeros(N, dtype=np.complex128)
    copy_len = min(n_in, N)
    buf[:copy_len] = arr[:copy_len]

    if N not in _BIT_REV_CACHE:
        bits = int(math.log2(N))
        idx = np.arange(N, dtype=np.int64)
        rev = np.zeros(N, dtype=np.int64)
        for b in range(bits):
            rev = (rev << 1) | ((idx >> b) & 1)
        _BIT_REV_CACHE[N] = rev
    buf = buf[_BIT_REV_CACHE[N]]

    sign = 2j if inverse else -2j
    size = 2
    while size <= N:
        half = size // 2
        twiddles = np.exp(sign * np.pi * np.arange(half) / size)
        reshaped = buf.reshape(-1, size)
        even = reshaped[:, :half].copy()
        odd = reshaped[:, half:] * twiddles
        reshaped[:, :half] = even + odd
        reshaped[:, half:] = even - odd
        size *= 2
    return (buf / N) if inverse else buf


def make_window(window_type: str, N: int) -> np.ndarray:
    if window_type == "none":
        return np.ones(N, dtype=np.float64)
    n = np.arange(N, dtype=np.float64)
    denom = max(N - 1, 1)
    if window_type == "hamming":
        return 0.54 - 0.46 * np.cos(2.0 * math.pi * n / denom)
    if window_type == "hann":
        return 0.5 * (1.0 - np.cos(2.0 * math.pi * n / denom))
    if window_type == "blackmanharris":
        a0, a1, a2, a3 = 0.35875, 0.48829, 0.14128, 0.01168
        w = 2.0 * math.pi * n / denom
        return a0 - a1 * np.cos(w) + a2 * np.cos(2.0 * w) - a3 * np.cos(3.0 * w)
    raise ValueError(f"Window tidak dikenal: {window_type}")


def hamming_window(N: int) -> np.ndarray:
    return make_window("hamming", N)


def hann_window(N: int) -> np.ndarray:
    return make_window("hann", N)


def freq_bins(N: int, sample_rate: int) -> np.ndarray:
    return np.arange(N, dtype=np.float64) * sample_rate / N


def compute_spectrum(
    signal: np.ndarray,
    sample_rate: int,
    frame_sec: float | None = None,
    window_type: str = "hamming",
    n_fft: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    n_samples = len(signal) if frame_sec is None else min(len(signal), int(sample_rate * frame_sec))
    frame = np.asarray(signal[:n_samples], dtype=np.float64) * make_window(window_type, n_samples)
    fft_len = n_fft if (n_fft is not None and n_fft >= n_samples) else 1 << int(math.ceil(math.log2(max(n_samples, 2))))
    spec_full = np.abs(fft_fast(frame, n_fft=fft_len))[: fft_len // 2]
    freqs = freq_bins(fft_len, sample_rate)[: fft_len // 2]
    return freqs, spec_full


def detect_pitch_fft(
    signal: np.ndarray,
    sample_rate: int,
    frame_sec: float = 0.25,
    window_type: str = "hamming",
    n_fft: int | None = None,
    f_min: float = 80.0,
    f_max: float = 2000.0,
) -> float:
    freqs, spec = compute_spectrum(signal, sample_rate, frame_sec, window_type, n_fft)
    mask = (freqs >= f_min) & (freqs <= f_max)
    sub_spec = spec[mask]
    return float(freqs[mask][int(np.argmax(sub_spec))]) if len(sub_spec) else 0.0


def detect_pitch_parabolic(
    signal: np.ndarray,
    sample_rate: int,
    frame_sec: float = 0.25,
    window_type: str = "hann",
    n_fft: int | None = None,
    f_min: float = 80.0,
    f_max: float = 2000.0,
) -> float:
    freqs, spec = compute_spectrum(signal, sample_rate, frame_sec, window_type, n_fft)
    idxs = np.flatnonzero((freqs >= f_min) & (freqs <= f_max))
    if len(idxs) == 0:
        return 0.0
    k = int(idxs[int(np.argmax(spec[idxs]))])
    if 0 < k < len(spec) - 1:
        a, b, g = math.log(spec[k - 1] + 1e-12), math.log(spec[k] + 1e-12), math.log(spec[k + 1] + 1e-12)
        denom = a - 2.0 * b + g
        delta = max(-0.5, min(0.5, 0.5 * (a - g) / denom)) if abs(denom) > 1e-12 else 0.0
        return float(freqs[k] + delta * (freqs[1] - freqs[0]))
    return float(freqs[k])


def detect_pitch_hps(
    signal: np.ndarray,
    sample_rate: int,
    harmonics: int = 4,
    frame_sec: float = 0.25,
    window_type: str = "hann",
    n_fft: int | None = None,
    f_min: float = 80.0,
    f_max: float = 1500.0,
) -> float:
    freqs, spec = compute_spectrum(signal, sample_rate, frame_sec, window_type, n_fft)
    hps = spec.copy()
    for h in range(2, harmonics + 1):
        dec = spec[::h]
        hps[: len(dec)] *= dec
    mask = (freqs >= f_min) & (freqs <= f_max)
    sub_hps = hps[mask]
    return float(freqs[mask][int(np.argmax(sub_hps))]) if len(sub_hps) else 0.0


def detect_autocorrelation(
    signal: np.ndarray,
    sample_rate: int,
    frame_sec: float = 0.25,
    f_min: float = 80.0,
    f_max: float = 1200.0,
) -> float:
    n = min(len(signal), int(sample_rate * frame_sec))
    x = signal[:n].astype(np.float64) - np.mean(signal[:n])
    n_fft = 1 << int(math.ceil(math.log2(max(2 * n, 2))))
    spec = fft_fast(x, n_fft=n_fft)
    corr = fft_fast(spec * np.conj(spec), n_fft=n_fft, inverse=True).real[:n]
    corr = corr / (corr[0] + 1e-12)
    lag_min = max(1, int(sample_rate / f_max))
    lag_max = min(len(corr) - 1, int(sample_rate / f_min))
    best_lag = lag_min + int(np.argmax(corr[lag_min:lag_max]))
    return float(sample_rate / best_lag)


def extract_spectral_summary(signal: np.ndarray, sample_rate: int, frame_sec: float = 0.5) -> Dict[str, float]:
    freqs, mags = compute_spectrum(signal, sample_rate, frame_sec=frame_sec, window_type="hamming")
    mags = mags / max(len(mags) * 2, 1)
    dom_idx = int(np.argmax(mags[1:]) + 1)
    mag_sum = float(np.sum(mags)) + 1e-12
    centroid = float(np.sum(freqs * mags) / mag_sum)
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * mags) / mag_sum))
    return {
        "fundamental_freq": float(freqs[dom_idx]),
        "dominant_amp": float(mags[dom_idx]),
        "spectral_centroid": centroid,
        "spectral_bandwidth": bandwidth,
    }
