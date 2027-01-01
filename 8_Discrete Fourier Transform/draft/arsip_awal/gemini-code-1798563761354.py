import time
import numpy as np


def preprocess_signal(
    signal: np.ndarray,
    dc_removal: bool = True,
    pre_emphasis: float = 0.0,
    peak_norm: bool = True,
) -> np.ndarray:
    x = signal.astype(np.float64).copy()
    if dc_removal:
        x = x - np.mean(x)
    if pre_emphasis > 0.0:
        x = np.append(x[0], x[1:] - pre_emphasis * x[:-1])
    if peak_norm:
        m = np.max(np.abs(x))
        if m > 0:
            x = x / m
    return x


def direct_dft_magnitude(x: np.ndarray, n_fft: int | None = None) -> np.ndarray:
    """DFT langsung O(N^2) tanpa fungsi window apa pun."""
    x_arr = np.asarray(x, dtype=np.float64)
    N = len(x_arr)
    M = N if n_fft is None else n_fft
    padded = np.zeros(M, dtype=np.float64)
    padded[: min(N, M)] = x_arr[: min(N, M)]

    n = np.arange(M, dtype=np.float64)
    k = n.reshape((M, 1))
    exponent = -2j * np.pi * k * n / M
    X = np.exp(exponent) @ padded
    return np.abs(X[: M // 2 + 1])


def fft_spectrum(x: np.ndarray, sr: int, n_fft: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Spektrum magnitudo berbasis FFT (tanpa windowing)."""
    N = len(x)
    M = N if n_fft is None else n_fft
    X = np.fft.rfft(x, n=M)
    freqs = np.fft.rfftfreq(M, d=1.0 / sr)
    return freqs, np.abs(X)


def estimate_f0_dft(x: np.ndarray, sr: int, n_fft: int | None = None, f_min: float = 70.0, f_max: float = 900.0) -> float:
    freqs, mag = fft_spectrum(x, sr, n_fft=n_fft)
    mask = (freqs >= f_min) & (freqs <= f_max)
    if not np.any(mask):
        return 0.0
    return float(freqs[mask][np.argmax(mag[mask])])


def estimate_f0_autocorr(x: np.ndarray, sr: int, f_min: float = 70.0, f_max: float = 900.0) -> float:
    """Estimasi pitch domain waktu via autokorelasi ternormalisasi."""
    x_zm = x - np.mean(x)
    corr = np.correlate(x_zm, x_zm, mode="full")[len(x_zm) - 1 :]
    if corr[0] <= 0:
        return 0.0
    corr = corr / corr[0]
    lag_min = max(1, int(sr / f_max))
    lag_max = min(len(corr) - 1, int(sr / f_min))
    if lag_max <= lag_min:
        return 0.0
    best_lag = lag_min + int(np.argmax(corr[lag_min:lag_max]))
    return float(sr / best_lag)


def extract_spectral_vector(x: np.ndarray, sr: int, n_bins: int = 32, f_max: float = 4000.0) -> np.ndarray:
    """Fitur ringkas berbasis bin DFT (tanpa window) untuk klasifikasi jarak kosinus."""
    freqs, mag = fft_spectrum(x, sr, n_fft=max(2048, len(x)))
    mask = freqs <= f_max
    f_sub, m_sub = freqs[mask], mag[mask]
    edges = np.linspace(0.0, f_max, n_bins + 1)
    feat = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_bins):
        sel = (f_sub >= edges[i]) & (f_sub < edges[i + 1])
        if np.any(sel):
            feat[i] = np.mean(m_sub[sel])
    norm = np.linalg.norm(feat)
    return feat / norm if norm > 0 else feat


def benchmark_dft_vs_fft(x: np.ndarray, sr: int, lengths: list[int]) -> list[dict]:
    rows = []
    for N in lengths:
        seg = x[:N] if len(x) >= N else np.pad(x, (0, N - len(x)))
        t0 = time.perf_counter()
        mag_dft = direct_dft_magnitude(seg)
        t_dft = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _, mag_fft = fft_spectrum(seg, sr, n_fft=N)
        t_fft = (time.perf_counter() - t0) * 1000.0

        diff = float(np.max(np.abs(mag_dft - mag_fft)))
        rows.append({"N": N, "dft_ms": t_dft, "fft_ms": t_fft, "max_abs_diff": diff})
    return rows