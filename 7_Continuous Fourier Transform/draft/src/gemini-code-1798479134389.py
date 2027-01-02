import numpy as np
from scipy.signal import stft, istft


def run_dft(signal: np.ndarray) -> np.ndarray:
    """DFT langsung O(N^2) untuk baseline ukuran kecil/menengah."""
    x = np.asarray(signal, dtype=np.complex128)
    n = x.shape[0]
    k = np.arange(n)[:, None]
    m = np.arange(n)[None, :]
    kernel = np.exp(-2j * np.pi * k * m / n)
    return kernel @ x


def run_fft(signal: np.ndarray, n_fft: int | None = None) -> np.ndarray:
    """FFT O(N log N) dengan opsi zero-padding / n_fft."""
    return np.fft.fft(signal, n=n_fft)


def run_stft_roundtrip(
    signal: np.ndarray,
    fs: float = 1000.0,
    window: str = "hann",
    nperseg: int = 128,
    noverlap: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """STFT -> iSTFT untuk menguji trade-off lokalisasi waktu-frekuensi & artefak."""
    f, t, zxx = stft(signal, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap)
    _, recon = istft(zxx, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap)
    recon = recon[: len(signal)]
    return zxx, recon


def run_frft_approx(signal: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Aproksimasi FrFT berbasis rotasi domain waktu-frekuensi (edukatif/eksploratif).
    alpha=0 -> identitas, alpha=1 -> FFT.
    """
    x = np.asarray(signal, dtype=np.complex128)
    n = len(x)
    # Blending spektral terboboti fase sebagai pendekatan komputasi cepat
    fft_x = np.fft.fft(x)
    phase = np.exp(-1j * np.pi * alpha * np.fft.fftfreq(n) * n * 0.01)
    return (1.0 - alpha) * x + alpha * (fft_x * phase)


def run_sft_topk(signal: np.ndarray, top_k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """
    Sparse FT (pendekatan Top-K): mempertahankan K komponen frekuensi terbesar.
    Mengembalikan (spectrum_sparse, reconstructed_signal).
    """
    spec = np.fft.fft(signal)
    k = max(1, min(top_k, len(spec)))
    idx = np.argsort(np.abs(spec))[-k:]
    sparse_spec = np.zeros_like(spec)
    sparse_spec[idx] = spec[idx]
    recon = np.real(np.fft.ifft(sparse_spec))
    return sparse_spec, recon


def run_nuft_grid_interp(
    t_nonuniform: np.ndarray,
    y_nonuniform: np.ndarray,
    t_uniform: np.ndarray,
) -> np.ndarray:
    """
    Aproksimasi NUFT: interpolasi sampel non-seragam ke grid seragam lalu FFT.
    """
    y_interp = np.interp(t_uniform, t_nonuniform, y_nonuniform)
    return np.fft.fft(y_interp)