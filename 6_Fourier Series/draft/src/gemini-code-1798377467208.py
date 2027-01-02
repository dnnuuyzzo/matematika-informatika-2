from __future__ import annotations
import numpy as np


def evaluate_reconstruction(target: np.ndarray, recon: np.ndarray, fs: float) -> dict[str, float]:
    err = target - recon
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))

    sig_power = float(np.mean(target**2)) + 1e-12
    noise_power = float(np.mean(err**2)) + 1e-12
    snr_db = float(10.0 * np.log10(sig_power / noise_power))

    # Log-Spectral Distance (LSD) sederhana
    mag_t = np.abs(np.fft.rfft(target)) + 1e-8
    mag_r = np.abs(np.fft.rfft(recon)) + 1e-8
    lsd = float(np.sqrt(np.mean((20.0 * np.log10(mag_t / mag_r)) ** 2)))

    # Rasio energi dalam pita pendengaran (20 Hz - 20 kHz)
    freqs = np.fft.rfftfreq(len(recon), d=1.0 / fs)
    spec_r = np.abs(np.fft.rfft(recon)) ** 2
    band_mask = (freqs >= 20.0) & (freqs <= 20_000.0)
    band_ratio = float(np.sum(spec_r[band_mask]) / (np.sum(spec_r) + 1e-12))

    return {
        "mse": mse,
        "rmse": rmse,
        "snr_db": snr_db,
        "lsd_db": lsd,
        "band_energy_ratio": band_ratio,
    }