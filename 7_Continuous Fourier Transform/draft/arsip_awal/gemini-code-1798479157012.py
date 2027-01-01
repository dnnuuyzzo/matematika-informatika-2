import numpy as np
from .datasets import make_chirp, make_nonuniform_sample, make_sparse_harmonic
from .metrics import mse, snr_db
from .transforms import run_nuft_grid_interp, run_sft_topk, run_stft_roundtrip


def ablate_stft_windowing(fs: float = 1000.0) -> list[dict]:
    _, sig = make_chirp(n=2048, fs=fs, noise_std=0.05)
    configs = [
        ("hann", 128, 64),
        ("hann", 512, 256),
        ("hamming", 256, 128),
        ("boxcar", 256, 0),
    ]
    rows = []
    for win, nperseg, noverlap in configs:
        _, recon = run_stft_roundtrip(sig, fs=fs, window=win, nperseg=nperseg, noverlap=noverlap)
        rows.append({
            "window": win,
            "nperseg": nperseg,
            "noverlap": noverlap,
            "mse": mse(sig, recon),
            "snr_db": snr_db(sig, recon),
        })
    return rows


def ablate_sft_topk(fs: float = 1000.0) -> list[dict]:
    _, sig = make_sparse_harmonic(n=1024, fs=fs, n_tones=3, noise_std=0.02)
    rows = []
    for k in [1, 3, 6, 12, 32, 128]:
        _, recon = run_sft_topk(sig, top_k=k)
        rows.append({
            "top_k": k,
            "mse": mse(sig, recon),
            "snr_db": snr_db(sig, recon),
        })
    return rows


def ablate_nuft_jitter(fs: float = 1000.0) -> list[dict]:
    rows = []
    for ratio in [0.05, 0.15, 0.35, 0.70]:
        t_u, t_nu, y_nu, y_ref = make_nonuniform_sample(n=1024, fs=fs, jitter_ratio=ratio)
        spec = run_nuft_grid_interp(t_nu, y_nu, t_u)
        recon = np.real(np.fft.ifft(spec))
        rows.append({
            "jitter_ratio": ratio,
            "mse": mse(y_ref, recon),
            "snr_db": snr_db(y_ref, recon),
        })
    return rows