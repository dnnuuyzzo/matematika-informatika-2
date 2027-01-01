"""
Pembelajaran Bertahap: STFT & Frekuensi Dasar Talempong
Berdasarkan jurnal: Hernanda & Yusfi (2024), Jurnal Fisika Unand, 13(5), 677-683.

Struktur modul:
1. dft_from_scratch()         -> DFT murni (tanpa np.fft) + ilustrasi numerik kecil
2. hamming_window()           -> Windowing manual & analisis leakage
3. frame_signal()             -> Frame blocking & overlap (hop_size)
4. stft_from_scratch()        -> STFT dari nol (menggunakan DFT murni atau opsi FFT)
5. simulate_talempong_signal() -> Sinyal teredam (damped) + harmonik + noise
6. estimate_fundamental_freq()  -> Estimasi f0 & metrik error/akurasi ala Tabel 3
7. run_experiments()          -> Eksperimen window length, hop_size, dan visualisasi
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# TAHAP 1: DFT DARI NOL (INTUISI & MATEMATIKA)
# =============================================================================
def dft_from_scratch(x: np.ndarray) -> np.ndarray:
    """
    Menghitung Discrete Fourier Transform (DFT) secara langsung:
        X[k] = sum_{n=0}^{N-1} x[n] * exp(-j * 2 * pi * k * n / N)

    Catatan jurnal: Persamaan (1)-(2) memakai tanda +i*w*t; di sini kita pakai
    konvensi standar DSP (-j) agar fase konsisten dengan FFT modern.
    """
    x = np.asarray(x, dtype=np.float64)
    n_samples = x.shape[0]
    n = np.arange(n_samples, dtype=np.float64)
    k = n.reshape((n_samples, 1))
    twiddle = np.exp(-1j * 2.0 * np.pi * k * n / n_samples)
    return twiddle @ x


def demo_numerical_dft() -> None:
    """Ilustrasi numerik kecil (N=4) agar rumus DFT terasa nyata."""
    x = np.array([1.0, 0.0, -1.0, 0.0])  # cos(pi*n/2) -> puncak di k=1
    X = dft_from_scratch(x)
    print("=== [Tahap 1] Ilustrasi Numerik DFT (N=4) ===")
    print("x[n] =", x)
    for k, val in enumerate(X):
        print(f"  X[{k}] = {val.real:+.3f} {val.imag:+.3f}j | |X[{k}]| = {abs(val):.3f}")
    print()


# =============================================================================
# TAHAP 2: WINDOWING (HAMMING) & FRAME BLOCKING
# =============================================================================
def hamming_window(window_length: int) -> np.ndarray:
    """
    Hamming window diskrit:
        w[n] = 0.54 - 0.46 * cos(2 * pi * n / (M - 1))
    Fungsi: meredam diskontinuitas di ujung frame untuk menekan spectral leakage.
    """
    if window_length <= 1:
        return np.ones(max(window_length, 1), dtype=np.float64)
    n = np.arange(window_length, dtype=np.float64)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (window_length - 1))


def frame_signal(
    signal: np.ndarray, frame_length: int, hop_size: int
) -> np.ndarray:
    """
    Frame blocking: memotong sinyal 1D menjadi matriks (num_frames, frame_length).
    Jika sisa sampel di akhir kurang dari frame_length, di-pad nol agar tidak hilang.
    """
    signal = np.asarray(signal, dtype=np.float64)
    n_samples = signal.shape[0]
    if n_samples < frame_length:
        padded = np.pad(signal, (0, frame_length - n_samples))
        return padded[np.newaxis, :]

    num_frames = 1 + math.ceil((n_samples - frame_length) / hop_size)
    total_needed = (num_frames - 1) * hop_size + frame_length
    padded = np.pad(signal, (0, max(0, total_needed - n_samples)))

    frames = np.empty((num_frames, frame_length), dtype=np.float64)
    for m in range(num_frames):
        start = m * hop_size
        frames[m] = padded[start : start + frame_length]
    return frames


# =============================================================================
# TAHAP 3: STFT DARI NOL
# =============================================================================
def stft_from_scratch(
    signal: np.ndarray,
    fs: int,
    frame_length: int = 512,
    hop_size: int = 128,
    window_fn: Callable[[int], np.ndarray] = hamming_window,
    use_numpy_fft: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Menghitung STFT:
        1. Frame blocking
        2. Perkalian window per frame
        3. Transformasi Fourier (DFT murni atau np.fft.rfft untuk eksperimen cepat)

    Mengembalikan:
        times: array waktu pusat tiap frame (detik)
        freqs: array frekuensi positif (Hz)
        mag_db: magnitudo spektrum dalam dB, bentuk (num_frames, num_freq_bins)
    """
    frames = frame_signal(signal, frame_length, hop_size)
    win = window_fn(frame_length)
    windowed = frames * win[np.newaxis, :]

    num_frames = windowed.shape[0]
    if use_numpy_fft:
        spectra = np.fft.rfft(windowed, axis=1)
        freqs = np.fft.rfftfreq(frame_length, d=1.0 / fs)
    else:
        half = frame_length // 2 + 1
        spectra = np.empty((num_frames, half), dtype=np.complex128)
        for m in range(num_frames):
            full_dft = dft_from_scratch(windowed[m])
            spectra[m] = full_dft[:half]
        freqs = np.arange(half) * (fs / frame_length)

    mag = np.abs(spectra)
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12) / (np.max(mag) + 1e-12))
    times = (np.arange(num_frames) * hop_size + frame_length / 2.0) / fs
    return times, freqs, mag_db


# =============================================================================
# TAHAP 4: SIMULASI SINYAL TALEMPONG & ESTIMASI FREKUENSI DASAR
# =============================================================================
def simulate_talempong_signal(
    f0: float,
    fs: int = 8000,
    duration: float = 2.0,
    decay_tau: float = 0.25,
    noise_std: float = 0.015,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mensimulasikan pukulan talempong: peluruhan eksponensial + f0 + harmonik lemah
    + noise (mendekati karakteristik sinyal teredam pada jurnal).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * duration), dtype=np.float64) / fs
    envelope = np.exp(-t / decay_tau)

    # Sedikit attack di awal agar tidak terlalu patah
    attack = np.minimum(t / 0.01, 1.0)
    signal = envelope * attack * (
        1.0 * np.sin(2.0 * np.pi * f0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t + 0.4)
        + 0.12 * np.sin(2.0 * np.pi * 3.0 * f0 * t + 1.1)
    )
    signal += rng.normal(0.0, noise_std, size=t.shape)
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak
    return t, signal


def estimate_fundamental_freq(
    signal: np.ndarray,
    fs: int,
    f_min: float = 200.0,
    f_max: float = 2000.0,
    frame_length: int = 2048,
    hop_size: int = 512,
) -> float:
    """
    Mengestimasi frekuensi dasar (f0) dengan merata-ratakan spektrum magnitudo
    pada fase awal-menengah (setelah transient sangat awal), lalu mencari puncak
    di rentang [f_min, f_max].
    """
    frames = frame_signal(signal, frame_length, hop_size)
    win = hamming_window(frame_length)
    # Ambil maksimal 60% frame pertama (saat energi talempong masih jelas)
    active_count = max(1, int(0.6 * frames.shape[0]))
    active_frames = frames[:active_count] * win[np.newaxis, :]

    spec = np.abs(np.fft.rfft(active_frames, axis=1))
    mean_spec = np.mean(spec, axis=0)
    freqs = np.fft.rfftfreq(frame_length, d=1.0 / fs)

    mask = (freqs >= f_min) & (freqs <= f_max)
    sub_freqs = freqs[mask]
    sub_spec = mean_spec[mask]
    return float(sub_freqs[int(np.argmax(sub_spec))])


def evaluate_table3_style(records: List[Tuple[str, float, float]]) -> None:
    """
    Menghitung persentase error & akurasi seperti perbandingan Tabel 3 di jurnal:
        error(%) = |f_ukur - f_standar| / f_standar * 100
        akurasi(%) = 100 - error(%)
    """
    print("=== [Tahap 5] Evaluasi Frekuensi Dasar (Gaya Tabel 3) ===")
    errors = []
    for label, f_est, f_std in records:
        err = abs(f_est - f_std) / f_std * 100.0
        acc = 100.0 - err
        errors.append(err)
        print(
            f"  {label:6s} | Est: {f_est:7.2f} Hz | Std: {f_std:7.2f} Hz "
            f"| Err: {err:5.2f}% | Acc: {acc:6.2f}%"
        )
    mean_err = float(np.mean(errors))
    print(f"  Rata-rata Error: {mean_err:.2f}% | Akurasi: {100.0 - mean_err:.2f}%\n")


# =============================================================================
# TAHAP 6: EKSPERIMEN KECIL & VISUALISASI
# =============================================================================
def run_experiments_and_plots() -> None:
    fs = 8000
    f0_target = 470.53  # Contoh rata-rata Talempong 1 (A#4) pada Tabel 1 & 3
    t, sig = simulate_talempong_signal(f0=f0_target, fs=fs, duration=2.0)

    # Eksperimen A: Bandingkan DFT murni vs np.fft.rfft pada 1 frame pendek
    sample_frame = (sig[:256] * hamming_window(256))
    dft_mag = np.abs(dft_from_scratch(sample_frame)[:129])
    fft_mag = np.abs(np.fft.rfft(sample_frame))
    diff = np.max(np.abs(dft_mag - fft_mag))
    print(f"=== [Tahap 6] Verifikasi DFT Murni vs FFT: max diff = {diff:.2e} ===")

    # Eksperimen B: Trade-off frame_length (resolusi waktu vs frekuensi)
    configs: List[Dict[str, int]] = [
        {"frame_length": 256, "hop_size": 64},
        {"frame_length": 1024, "hop_size": 256},
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Plot 1: Sinyal waktu teredam
    axes[0, 0].plot(t, sig, linewidth=0.9)
    axes[0, 0].set_title("Simulasi Sinyal Talempong (Damped)")
    axes[0, 0].set_xlabel("Waktu (s)")
    axes[0, 0].set_ylabel("Amplitudo")

    # Plot 2: Perbandingan Hamming window
    w = hamming_window(256)
    axes[0, 1].plot(w)
    axes[0, 1].set_title("Hamming Window (M=256)")
    axes[0, 1].set_xlabel("Indeks n")
    axes[0, 1].set_ylabel("Bobot w[n]")

    # Plot 3 & 4: Spektrogram STFT (2D heatmap, setara irisan Gambar 5)
    for idx, cfg in enumerate(configs):
        fl, hs = cfg["frame_length"], cfg["hop_size"]
        times, freqs, mag_db = stft_from_scratch(
            sig, fs=fs, frame_length=fl, hop_size=hs, use_numpy_fft=True
        )
        ax = axes[1, idx]
        pcm = ax.pcolormesh(times, freqs, mag_db.T, shading="auto", vmin=-80, vmax=0)
        ax.set_ylim(0, 2000)
        ax.set_title(f"STFT (frame={fl}, hop={hs})")
        ax.set_xlabel("Waktu (s)")
        ax.set_ylabel("Frekuensi (Hz)")
        fig.colorbar(pcm, ax=ax, label="dB")

    plt.tight_layout()
    plt.savefig("talempong_stft_learning.png", dpi=150)
    print("Plot tersimpan ke: talempong_stft_learning.png")

    # Evaluasi sampel ala Tabel 3 (menggunakan nilai acuan jurnal)
    sample_records = [
        ("T1", estimate_fundamental_freq(simulate_talempong_signal(470.53, fs)[1], fs), 466.16),
        ("T6", estimate_fundamental_freq(simulate_talempong_signal(733.86, fs)[1], fs), 739.99),
        ("T7", estimate_fundamental_freq(simulate_talempong_signal(935.19, fs)[1], fs), 932.33),
    ]
    evaluate_table3_style(sample_records)


if __name__ == "__main__":
    demo_numerical_dft()
    run_experiments_and_plots()