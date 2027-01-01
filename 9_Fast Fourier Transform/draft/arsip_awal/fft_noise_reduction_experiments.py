"""
Eksperimen & Eksplorasi Lanjutan: Penghilangan Noise Sinyal Suara Berbasis FFT
==============================================================================
Terinspirasi dari jurnal:
"Simulasi Penghilangan Noise Pada Sinyal Suara Menggunakan Metode Fast Fourier Transform (FFT)"
(Muhammad Satria Adhi et al., J. of INISTA, Vol. 1, No. 2, Mei 2019).

Catatan:
Program ini BUKAN replikasi persis dari simulasi MATLAB di jurnal asli, melainkan
platform eksperimen modular untuk menguji hyperparameter, membandingkan algoritma,
variasi jenis noise, dan ablation study guna memahami trade-off setiap komponen.

Penggunaan:
    python fft_noise_reduction_experiments.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal


# ==============================================================================
# 1. MODUL METRIK EVALUASI
# ==============================================================================

def compute_snr(clean: np.ndarray, test: np.ndarray) -> float:
    """Menghitung Signal-to-Noise Ratio (dB) antara sinyal bersih dan sinyal uji."""
    noise = clean - test
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power < 1e-12:
        return 100.0
    return float(10.0 * np.log10(signal_power / noise_power))


def compute_mse(clean: np.ndarray, test: np.ndarray) -> float:
    """Menghitung Mean Squared Error (MSE)."""
    return float(np.mean((clean - test) ** 2))


def compute_correlation(clean: np.ndarray, test: np.ndarray) -> float:
    """Menghitung korelasi Pearson untuk mengukur kemiripan bentuk gelombang."""
    if np.std(clean) < 1e-12 or np.std(test) < 1e-12:
        return 0.0
    return float(np.corrcoef(clean, test)[0, 1])


@dataclass
class EvalResult:
    name: str
    input_snr_db: float
    output_snr_db: float
    delta_snr_db: float
    mse: float
    correlation: float


def evaluate_denoising(
    name: str, clean: np.ndarray, noisy: np.ndarray, denoised: np.ndarray
) -> EvalResult:
    in_snr = compute_snr(clean, noisy)
    out_snr = compute_snr(clean, denoised)
    return EvalResult(
        name=name,
        input_snr_db=in_snr,
        output_snr_db=out_snr,
        delta_snr_db=out_snr - in_snr,
        mse=compute_mse(clean, denoised),
        correlation=compute_correlation(clean, denoised),
    )


# ==============================================================================
# 2. MODUL GENERATOR DATASET SINTETIS (Sinyal Suara & Variasi Noise)
# ==============================================================================

def generate_synthetic_speech(
    sr: int = 16000, duration: float = 2.5, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Membuat sinyal sintetis menyerupai karakter dasar suara manusia (speech-like):
    - Frekuensi fundamental (F0) ~ 150 Hz + harmonik (300, 450, 600, 900, 1200 Hz)
    - Amplop suku kata (syllable modulation) sehingga ada jeda hening seperti bicara nyata.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    # Modulasi frekuensi kecil (intonasi alami)
    f0 = 150.0 + 15.0 * np.sin(2 * np.pi * 1.2 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr

    clean = (
        0.50 * np.sin(phase)
        + 0.30 * np.sin(2 * phase)
        + 0.18 * np.sin(3 * phase)
        + 0.10 * np.sin(4 * phase)
        + 0.06 * np.sin(6 * phase)
        + 0.04 * np.sin(8 * phase)
    )

    # Amplop jeda bicara (mirip "halo selamat malam semua")
    envelope = np.zeros_like(t)
    segments = [(0.15, 0.55), (0.65, 1.15), (1.30, 1.75), (1.90, 2.35)]
    for start, end in segments:
        idx = (t >= start) & (t <= end)
        seg_len = np.sum(idx)
        envelope[idx] = np.hanning(seg_len)

    clean = clean * envelope
    clean = clean / (np.max(np.abs(clean)) + 1e-12)
    return t, clean


def add_noise_at_snr(
    clean: np.ndarray, noise: np.ndarray, target_snr_db: float
) -> np.ndarray:
    """Menambahkan noise ke sinyal bersih dengan level SNR target (dalam dB)."""
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2) + 1e-12
    desired_noise_power = signal_power / (10 ** (target_snr_db / 10.0))
    scaled_noise = noise * np.sqrt(desired_noise_power / noise_power)
    return clean + scaled_noise


def generate_noise(
    noise_type: str, n_samples: int, sr: int = 16000, seed: int = 123
) -> np.ndarray:
    """
    Menghasilkan variasi noise sesuai skenario jurnal:
    - 'white': Gaussian white noise (broadband merata)
    - 'fan': Noise mesin kipas angin (hum frekuensi rendah 60/120 Hz + derau angin)
    - 'crowd': Simulasi keramaian/babble (energi dominan di pita suara 250-2500 Hz)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / sr

    if noise_type == "white":
        return rng.standard_normal(n_samples)

    elif noise_type == "fan":
        hum = 0.6 * np.sin(2 * np.pi * 60 * t) + 0.4 * np.sin(2 * np.pi * 120 * t)
        raw = rng.standard_normal(n_samples)
        b, a = sp_signal.butter(4, 300.0 / (sr / 2), btype="low")
        wind = sp_signal.filtfilt(b, a, raw)
        return hum + 2.0 * wind

    elif noise_type == "crowd":
        raw = rng.standard_normal(n_samples)
        b, a = sp_signal.butter(4, [250.0 / (sr / 2), 2500.0 / (sr / 2)], btype="band")
        babble = sp_signal.filtfilt(b, a, raw)
        mod = 0.6 + 0.4 * np.sin(2 * np.pi * 3.5 * t) * np.cos(2 * np.pi * 1.1 * t)
        return babble * mod

    else:
        raise ValueError(f"Tipe noise tidak dikenal: {noise_type}")


# ==============================================================================
# 3. MODUL ALGORITMA DENOISING
# ==============================================================================

def fft_global_threshold(
    noisy: np.ndarray,
    multiplier: float = 1.0,
    mode: str = "hard",
    window_type: str = "none",
) -> np.ndarray:
    """
    Baseline yang terinspirasi jurnal asli:
    Transformasi FFT global -> hitung rata-rata magnitudo -> thresholding -> IFFT.

    Parameter:
        multiplier: Faktor pengali terhadap mean(|X(f)|) untuk menentukan threshold.
        mode: 'hard' (nol-kan di bawah threshold) atau 'soft' (shrinkage).
        window_type: 'none' (rectangular) atau 'hann' (untuk ablation study).
    """
    n = len(noisy)
    if window_type == "hann":
        win = np.hanning(n)
        x_in = noisy * win
    else:
        win = np.ones(n)
        x_in = noisy

    spectrum = np.fft.rfft(x_in)
    mag = np.abs(spectrum)
    phase = np.angle(spectrum)

    threshold = multiplier * np.mean(mag)

    if mode == "hard":
        filtered_mag = np.where(mag >= threshold, mag, 0.0)
    elif mode == "soft":
        filtered_mag = np.maximum(mag - threshold, 0.0)
    else:
        raise ValueError(f"Mode thresholding tidak dikenal: {mode}")

    filtered_spec = filtered_mag * np.exp(1j * phase)
    denoised = np.fft.irfft(filtered_spec, n=n)

    if window_type == "hann":
        # Normalisasi sederhana untuk menghindari pembagian nol di tepi
        denoised = np.where(win > 0.05, denoised / np.maximum(win, 0.05), denoised)
    return denoised


def stft_spectral_subtraction(
    noisy: np.ndarray,
    sr: int = 16000,
    nperseg: int = 512,
    alpha: float = 1.5,
    floor: float = 0.05,
    window: str = "hann",
) -> np.ndarray:
    """
    STFT Spectral Subtraction (pengembangan lanjutan dari Global FFT).
    Mengestimasi spektrum noise dari 10% frame awal (diasumsikan jeda/noise floor)
    atau persentil ke-20 magnitudo tiap frekuensi.
    """
    f, t, Zxx = sp_signal.stft(noisy, fs=sr, window=window, nperseg=nperseg)
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)

    # Estimasi profil noise per frekuensi menggunakan persentil rendah (lebih robust)
    noise_est = np.percentile(mag, 20, axis=1, keepdims=True)
    clean_mag = np.maximum(mag - alpha * noise_est, floor * noise_est)

    Zxx_clean = clean_mag * np.exp(1j * phase)
    _, denoised = sp_signal.istft(Zxx_clean, fs=sr, window=window, nperseg=nperseg)

    # Sesuaikan panjang output dengan input
    if len(denoised) >= len(noisy):
        return denoised[: len(noisy)]
    return np.pad(denoised, (0, len(noisy) - len(denoised)))


def bandpass_butterworth(
    noisy: np.ndarray,
    sr: int = 16000,
    lowcut: float = 100.0,
    highcut: float = 2000.0,
    order: int = 4,
) -> np.ndarray:
    """Baseline pembanding domain waktu-frekuensi: Butterworth Bandpass Filter."""
    nyq = 0.5 * sr
    b, a = sp_signal.butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return sp_signal.filtfilt(b, a, noisy)


# ==============================================================================
# 4. MODUL EKSPERIMEN
# ==============================================================================

def run_experiment_1_hyperparameter(
    clean: np.ndarray, noisy: np.ndarray
) -> Tuple[List[float], List[float], List[float]]:
    """
    Eksperimen 1: Hyperparameter Sweep pada Global FFT Hard Thresholding.
    Tujuan: Mengamati pengaruh faktor pengali threshold (k * mean|X(f)|) terhadap
            kualitas pemisahan noise (SNR) dan distorsi sinyal (MSE).
    """
    multipliers = [0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    snrs, mses = [], []
    for k in multipliers:
        out = fft_global_threshold(noisy, multiplier=k, mode="hard")
        snrs.append(compute_snr(clean, out))
        mses.append(compute_mse(clean, out))
    return multipliers, snrs, mses


def run_experiment_2_algorithms(
    clean: np.ndarray, noisy: np.ndarray, sr: int
) -> List[EvalResult]:
    """
    Eksperimen 2: Perbandingan Algoritma.
    Membandingkan Global FFT (Hard & Soft), STFT Spectral Subtraction, dan Bandpass Filter.
    """
    methods: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "Global FFT Hard (k=1.0)": lambda x: fft_global_threshold(x, 1.0, "hard"),
        "Global FFT Hard (k=2.0)": lambda x: fft_global_threshold(x, 2.0, "hard"),
        "Global FFT Soft (k=1.0)": lambda x: fft_global_threshold(x, 1.0, "soft"),
        "STFT Spectral Sub": lambda x: stft_spectral_subtraction(x, sr=sr, alpha=1.5),
        "Butterworth Bandpass": lambda x: bandpass_butterworth(x, sr=sr),
    }
    return [evaluate_denoising(name, clean, noisy, fn(noisy)) for name, fn in methods.items()]


def run_experiment_3_noise_types(
    clean: np.ndarray, sr: int, snr_levels: List[float] | None = None
) -> Dict[str, Dict[str, List[float]]]:
    """
    Eksperimen 3: Variasi Dataset/Jenis Noise (White, Fan, Crowd) pada beberapa SNR input.
    """
    if snr_levels is None:
        snr_levels = [0.0, 5.0, 10.0]

    noise_types = ["white", "fan", "crowd"]
    results: Dict[str, Dict[str, List[float]]] = {nt: {} for nt in noise_types}

    for nt in noise_types:
        base_noise = generate_noise(nt, len(clean), sr=sr)
        fft_deltas, stft_deltas = [], []
        for snr_in in snr_levels:
            noisy = add_noise_at_snr(clean, base_noise, snr_in)
            out_fft = fft_global_threshold(noisy, multiplier=1.5, mode="hard")
            out_stft = stft_spectral_subtraction(noisy, sr=sr, alpha=1.5)
            fft_deltas.append(compute_snr(clean, out_fft) - snr_in)
            stft_deltas.append(compute_snr(clean, out_stft) - snr_in)
        results[nt]["snr_in"] = snr_levels
        results[nt]["Global FFT"] = fft_deltas
        results[nt]["STFT SpecSub"] = stft_deltas
    return results


def run_experiment_4_ablation(
    clean: np.ndarray, noisy: np.ndarray, sr: int
) -> List[EvalResult]:
    """
    Eksperimen 4: Ablation Study.
    Mengisolasi efek dari: (a) Hard vs Soft thresholding, (b) Rectangular vs Hann window,
    (c) Global FFT vs Frame-based STFT.
    """
    configs = {
        "Global + Rect + Hard": fft_global_threshold(noisy, 1.5, "hard", "none"),
        "Global + Rect + Soft": fft_global_threshold(noisy, 1.5, "soft", "none"),
        "Global + Hann + Hard": fft_global_threshold(noisy, 1.5, "hard", "hann"),
        "STFT + Hann + Sub": stft_spectral_subtraction(noisy, sr=sr, window="hann"),
    }
    return [evaluate_denoising(name, clean, noisy, out) for name, out in configs.items()]


# ==============================================================================
# 5. VISUALISASI & RUNNER UTAMA
# ==============================================================================

def main() -> None:
    sr = 16000
    t, clean = generate_synthetic_speech(sr=sr, duration=2.5)
    white_noise = generate_noise("white", len(clean), sr=sr)
    noisy_white_5db = add_noise_at_snr(clean, white_noise, target_snr_db=5.0)

    # Jalankan semua eksperimen
    mults, exp1_snrs, exp1_mses = run_experiment_1_hyperparameter(clean, noisy_white_5db)
    exp2_res = run_experiment_2_algorithms(clean, noisy_white_5db, sr)
    exp3_res = run_experiment_3_noise_types(clean, sr, [0.0, 5.0, 10.0])
    exp4_res = run_experiment_4_ablation(clean, noisy_white_5db, sr)

    # Cetak ringkasan numerik ke terminal
    print("=== EKSPERIMEN 1: HYPERPARAMETER SWEEP (White Noise 5 dB) ===")
    for k, s, m in zip(mults, exp1_snrs, exp1_mses):
        print(f"k={k:.1f} | Output SNR={s:6.2f} dB | MSE={m:.5f}")

    print("\n=== EKSPERIMEN 2: PERBANDINGAN ALGORITMA (White Noise 5 dB) ===")
    for r in exp2_res:
        print(f"{r.name:25s} | Out SNR={r.output_snr_db:6.2f} dB | dSNR={r.delta_snr_db:+6.2f} dB | MSE={r.mse:.5f} | Corr={r.correlation:.3f}")

    print("\n=== EKSPERIMEN 3: VARIASI JENIS NOISE (Delta SNR dalam dB) ===")
    for nt, data in exp3_res.items():
        print(f"Noise={nt:6s} | Global FFT: {[round(x,2) for x in data['Global FFT']]} | STFT: {[round(x,2) for x in data['STFT SpecSub']]}")

    print("\n=== EKSPERIMEN 4: ABLATION STUDY (White Noise 5 dB) ===")
    for r in exp4_res:
        print(f"{r.name:22s} | Out SNR={r.output_snr_db:6.2f} dB | dSNR={r.delta_snr_db:+6.2f} dB | Corr={r.correlation:.3f}")

    # Buat visualisasi 2x2
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Eksperimen Lanjutan Penghilangan Noise Berbasis FFT", fontsize=14, fontweight="bold")

    # Panel 1: Hyperparameter Sweep
    ax1 = axes[0, 0]
    ax1.plot(mults, exp1_snrs, marker="o", color="#1f77b4", linewidth=2, label="Output SNR (dB)")
    ax1.axhline(5.0, color="gray", linestyle="--", label="Input SNR (5 dB)")
    ax1.set_title("Exp 1: Pengaruh Pengali Threshold (k)")
    ax1.set_xlabel("Multiplier k (× mean |X(f)|)")
    ax1.set_ylabel("SNR Output (dB)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Panel 2: Perbandingan Algoritma
    ax2 = axes[0, 1]
    names = [r.name.replace("Global FFT ", "FFT ") for r in exp2_res]
    dsnr = [r.delta_snr_db for r in exp2_res]
    colors = ["#4c72b0" if d >= 0 else "#c44e52" for d in dsnr]
    ax2.barh(names, dsnr, color=colors)
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_title("Exp 2: Perbandingan Algoritma (ΔSNR)")
    ax2.set_xlabel("Perubahan SNR (dB) — Lebih tinggi lebih baik")
    ax2.grid(True, axis="x", alpha=0.3)

    # Panel 3: Variasi Jenis Noise
    ax3 = axes[1, 0]
    x_pos = np.arange(3)
    width = 0.35
    fft_5db = [exp3_res[nt]["Global FFT"][1] for nt in ["white", "fan", "crowd"]]
    stft_5db = [exp3_res[nt]["STFT SpecSub"][1] for nt in ["white", "fan", "crowd"]]
    ax3.bar(x_pos - width / 2, fft_5db, width, label="Global FFT (k=1.5)", color="#4c72b0")
    ax3.bar(x_pos + width / 2, stft_5db, width, label="STFT Spectral Sub", color="#55a868")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(["White Noise", "Fan (Low-Freq)", "Crowd (Babble)"])
    ax3.set_title("Exp 3: Variasi Jenis Noise (Input SNR = 5 dB)")
    ax3.set_ylabel("ΔSNR (dB)")
    ax3.axhline(0, color="black", linewidth=0.8)
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend()

    # Panel 4: Ablation Study
    ax4 = axes[1, 1]
    ab_names = [r.name for r in exp4_res]
    ab_corr = [r.correlation for r in exp4_res]
    ax4.barh(ab_names, ab_corr, color="#8172b2")
    ax4.set_title("Exp 4: Ablation Study (Korelasi dgn Sinyal Asli)")
    ax4.set_xlabel("Korelasi Pearson (0–1)")
    ax4.set_xlim(0, 1.0)
    ax4.grid(True, axis="x", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_img = "fft_experiments_summary.png"
    plt.savefig(out_img, dpi=150)
    plt.close()
    print(f"\nVisualisasi disimpan ke: {os.path.abspath(out_img)}")


if __name__ == "__main__":
    main()
