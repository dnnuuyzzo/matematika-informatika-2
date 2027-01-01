"""
Replikasi Penelitian:
"Simulasi Penghilangan Noise Pada Sinyal Suara Menggunakan Metode Fast Fourier Transform (FFT)"
Penulis: Muhammad Satria Adhi, Alhamda Adisoka Bimantara, Danang Priambodo,
         Hanif Muslim Azhar, Apri Junaidi (2019)
Jurnal : J. OF INISTA, Vol. 1, No. 2, pp. 20-25, Mei 2019
DOI    : 10.20895/INISTA.V1I2

Catatan Replikasi:
- Alur sistem mengikuti Gambar 2 (Diagram Alur Proses Sistem) pada jurnal:
  1. Perekaman / pembacaan data suara (.wav)
  2. Transformasi sinyal domain waktu -> domain frekuensi dengan FFT
  3. Perhitungan nilai rata-rata magnitudo dan nilai ambang batas (threshold)
  4. Eliminasi komponen frekuensi di bawah nilai threshold (dianggap noise)
  5. Transformasi balik (IFFT) ke domain waktu untuk menghasilkan audio terfilter
- Keterbatasan dataset: File rekaman .wav asli dari peneliti tidak dipublikasikan,
  sehingga skrip ini menyediakan generator dataset sintetis yang menyerupai skenario
  pengujian pada jurnal (40.000 sampel):
    * Sampel 1: Sinyal suara simulasi + noise kipas angin (frekuensi rendah & broadband)
    * Sampel 2: Sinyal suara simulasi + noise kondisi ramai (multitone & broadband tinggi)
  Pengguna juga dapat memasukkan file .wav sendiri melalui argumen CLI `--input`.
- Keterbatasan parameter: Jurnal tidak mencantumkan konstanta pengali threshold (k)
  secara eksplisit. Oleh karena itu, parameter `threshold_factor` (default=1.0, yaitu
  threshold = 1.0 * mean(|FFT|)) dibuat dapat dikonfigurasi.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile


@dataclass
class FilterResult:
    """Menyimpan hasil proses pemfilteran FFT dan metrik evaluasi."""

    sample_rate: int
    raw_signal: np.ndarray
    filtered_signal: np.ndarray
    fft_raw: np.ndarray
    fft_filtered: np.ndarray
    freqs: np.ndarray
    mean_magnitude: float
    threshold: float
    removed_ratio: float
    metrics: Dict[str, Optional[float]]


# =============================================================================
# 1. PEMBUATAN & PEMBACAAN DATA AUDIO (.WAV)
# =============================================================================

def _generate_speech_like_signal(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Membuat sinyal sintetis menyerupai pola amplitudo ucapan manusia
    (burst/suku kata dengan jeda hening) seperti terlihat pada Gambar 3-5 jurnal.
    """
    # Frekuensi fundamental & harmonisa vokal sederhana (Hz)
    f0 = 180.0
    carrier = (
        0.50 * np.sin(2 * np.pi * f0 * t)
        + 0.30 * np.sin(2 * np.pi * (2 * f0) * t)
        + 0.15 * np.sin(2 * np.pi * (3 * f0) * t)
        + 0.10 * np.sin(2 * np.pi * 650.0 * t)
    )

    # Envelope (amplop) menyerupai beberapa penggal kata dan jeda hening
    envelope = np.zeros_like(t)
    segments = [
        (0.11, 0.18, 0.90),
        (0.20, 0.27, 0.65),
        (0.28, 0.38, 0.75),
        (0.79, 0.96, 1.00),
    ]
    n = len(t)
    for start_r, end_r, amp in segments:
        s_idx = int(start_r * n)
        e_idx = int(end_r * n)
        window = np.hanning(max(e_idx - s_idx, 2))
        envelope[s_idx:e_idx] = amp * window

    # Tambahkan sedikit modulasi amplitudo agar lebih natural
    mod = 0.75 + 0.25 * np.sin(2 * np.pi * 7.5 * t + rng.uniform(0, 2 * np.pi))
    speech = carrier * envelope * mod
    max_val = np.max(np.abs(speech))
    if max_val > 0:
        speech = speech / max_val
    return speech


def generate_synthetic_sample_1(
    num_samples: int = 40000, sample_rate: int = 16000, seed: int = 42
) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    Sampel 1 (meniru Gambar 4 jurnal):
    Sinyal ucapan + noise bunyi mesin kipas angin (dengung frekuensi rendah & angin).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples) / sample_rate
    clean = _generate_speech_like_signal(t, rng)

    # Simulasi noise kipas angin: hum 50/100/150 Hz + white noise ringan
    fan_hum = (
        0.04 * np.sin(2 * np.pi * 50.0 * t)
        + 0.03 * np.sin(2 * np.pi * 100.0 * t)
        + 0.02 * np.sin(2 * np.pi * 150.0 * t)
    )
    wind_noise = rng.normal(0.0, 0.045, size=num_samples)
    noisy = np.clip(clean + fan_hum + wind_noise, -1.0, 1.0)
    return sample_rate, clean, noisy


def generate_synthetic_sample_2(
    num_samples: int = 40000, sample_rate: int = 16000, seed: int = 123
) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    Sampel 2 (meniru Gambar 5 jurnal):
    Sinyal ucapan + noise kondisi ramai (latar belakang bising lebih kuat).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples) / sample_rate

    # Envelope lebih padat menyerupai rekaman kondisi ramai pada Gambar 5
    f0 = 210.0
    carrier = (
        0.45 * np.sin(2 * np.pi * f0 * t)
        + 0.25 * np.sin(2 * np.pi * 440.0 * t)
        + 0.20 * np.sin(2 * np.pi * 880.0 * t)
    )
    envelope = np.zeros_like(t)
    segments = [
        (0.10, 0.22, 0.95),
        (0.24, 0.35, 0.80),
        (0.37, 0.45, 0.70),
        (0.55, 0.72, 0.90),
        (0.74, 0.95, 0.85),
    ]
    n = len(t)
    for start_r, end_r, amp in segments:
        s_idx = int(start_r * n)
        e_idx = int(end_r * n)
        envelope[s_idx:e_idx] = amp * np.hanning(max(e_idx - s_idx, 2))
    clean = carrier * envelope
    clean = clean / (np.max(np.abs(clean)) + 1e-12)

    # Simulasi noise keramaian: beberapa komponen suara latar + broadband noise
    crowd_tones = (
        0.10 * np.sin(2 * np.pi * 120.0 * t)
        + 0.08 * np.sin(2 * np.pi * 310.0 * t)
        + 0.07 * np.sin(2 * np.pi * 520.0 * t)
        + 0.05 * np.sin(2 * np.pi * 1100.0 * t)
    )
    broadband = rng.normal(0.0, 0.12, size=num_samples)
    noisy = np.clip(clean + crowd_tones + broadband, -1.0, 1.0)
    return sample_rate, clean, noisy


def load_wav_file(filepath: str) -> Tuple[int, np.ndarray]:
    """Membaca file .wav, mengubah stereo ke mono (jika perlu), dan normalisasi ke [-1, 1]."""
    sample_rate, data = wavfile.read(filepath)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        max_int = np.iinfo(data.dtype).max
        data = data.astype(np.float64) / max_int
    else:
        data = data.astype(np.float64)
        max_val = np.max(np.abs(data))
        if max_val > 1.0:
            data = data / max_val
    return sample_rate, data


def save_wav_file(filepath: str, sample_rate: int, signal: np.ndarray) -> None:
    """Menyimpan sinyal float [-1, 1] ke file .wav 16-bit PCM."""
    clipped = np.clip(signal, -1.0, 1.0)
    pcm16 = (clipped * 32767).astype(np.int16)
    wavfile.write(filepath, sample_rate, pcm16)


# =============================================================================
# 2. METODE INTI: FAST FOURIER TRANSFORM (FFT) NOISE REDUCTION
# =============================================================================

def fft_noise_reduction(
    signal: np.ndarray,
    sample_rate: int,
    threshold_factor: float = 1.0,
    clean_reference: Optional[np.ndarray] = None,
) -> FilterResult:
    """
    Implementasi langsung diagram alur proses sistem pada jurnal (Gambar 2):
      1. Hitung FFT sinyal domain waktu -> domain frekuensi.
      2. Hitung rata-rata magnitudo dan tentukan nilai threshold.
      3. Eliminasi (set ke 0) semua komponen frekuensi di bawah nilai threshold.
      4. Lakukan IFFT untuk kembali ke domain waktu.
    """
    n = len(signal)
    fft_raw = np.fft.fft(signal)
    freqs = np.fft.fftfreq(n, d=1.0 / sample_rate)
    magnitudes = np.abs(fft_raw)

    # Nilai rata-rata magnitudo dan nilai ambang batas (threshold)
    mean_mag = float(np.mean(magnitudes))
    threshold = mean_mag * threshold_factor

    # Masking: pertahankan komponen >= threshold, nolkan yang < threshold
    mask = magnitudes >= threshold
    fft_filtered = np.where(mask, fft_raw, 0.0)
    removed_ratio = float(1.0 - (np.sum(mask) / n))

    # Transformasi balik ke domain waktu (ambil bagian real)
    filtered_signal = np.real(np.fft.ifft(fft_filtered))

    # Evaluasi kuantitatif
    metrics = evaluate_signal(
        raw_signal=signal,
        filtered_signal=filtered_signal,
        clean_reference=clean_reference,
    )

    return FilterResult(
        sample_rate=sample_rate,
        raw_signal=signal,
        filtered_signal=filtered_signal,
        fft_raw=fft_raw,
        fft_filtered=fft_filtered,
        freqs=freqs,
        mean_magnitude=mean_mag,
        threshold=threshold,
        removed_ratio=removed_ratio,
        metrics=metrics,
    )


# =============================================================================
# 3. EVALUASI KUANTITATIF
# =============================================================================

def _compute_snr_db(reference: np.ndarray, test: np.ndarray) -> float:
    noise = test - reference
    signal_power = np.mean(reference ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power == 0:
        return float("inf")
    return float(10.0 * np.log10(signal_power / noise_power))


def evaluate_signal(
    raw_signal: np.ndarray,
    filtered_signal: np.ndarray,
    clean_reference: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Menghitung metrik kualitas sinyal sebelum dan sesudah pemfilteran."""
    metrics: Dict[str, Optional[float]] = {
        "snr_before_db": None,
        "snr_after_db": None,
        "snr_improvement_db": None,
        "mse_before": None,
        "mse_after": None,
        "rmse_after": None,
        "pearson_corr_with_clean": None,
        "energy_retention_ratio": float(
            np.sum(filtered_signal ** 2) / (np.sum(raw_signal ** 2) + 1e-12)
        ),
    }

    if clean_reference is not None and len(clean_reference) == len(raw_signal):
        snr_before = _compute_snr_db(clean_reference, raw_signal)
        snr_after = _compute_snr_db(clean_reference, filtered_signal)
        mse_before = float(np.mean((raw_signal - clean_reference) ** 2))
        mse_after = float(np.mean((filtered_signal - clean_reference) ** 2))
        corr = float(np.corrcoef(clean_reference, filtered_signal)[0, 1])

        metrics["snr_before_db"] = snr_before
        metrics["snr_after_db"] = snr_after
        metrics["snr_improvement_db"] = snr_after - snr_before
        metrics["mse_before"] = mse_before
        metrics["mse_after"] = mse_after
        metrics["rmse_after"] = float(np.sqrt(mse_after))
        metrics["pearson_corr_with_clean"] = corr

    return metrics


# =============================================================================
# 4. VISUALISASI HASIL (MENYERUPAI GAMBAR 3, 4, DAN 5 PADA JURNAL)
# =============================================================================

def plot_time_domain_comparison(
    result: FilterResult, title_prefix: str, save_path: Optional[str] = None
) -> None:
    """Plot domain waktu: Rekaman Asli vs Hasil (meniru format MATLAB pada jurnal)."""
    samples = np.arange(len(result.raw_signal))

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    axes[0].plot(samples, result.raw_signal, linewidth=0.6)
    axes[0].set_title(f"{title_prefix} - Rekaman Asli")
    axes[0].set_ylabel("Amplitudo")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(samples, result.filtered_signal, linewidth=0.6)
    axes[1].set_title(f"{title_prefix} - Hasil (FFT Thresholding)")
    axes[1].set_xlabel("Indeks Sampel")
    axes[1].set_ylabel("Amplitudo")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_frequency_spectrum(
    result: FilterResult, title_prefix: str, save_path: Optional[str] = None
) -> None:
    """Plot spektrum magnitudo FFT sebelum & sesudah thresholding + garis threshold."""
    half = len(result.freqs) // 2
    freqs_pos = result.freqs[:half]
    mag_raw = np.abs(result.fft_raw[:half])
    mag_filt = np.abs(result.fft_filtered[:half])

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    axes[0].plot(freqs_pos, mag_raw, linewidth=0.7, label="|FFT(Asli)|")
    axes[0].axhline(
        result.threshold,
        color="red",
        linestyle="--",
        linewidth=1.0,
        label=f"Threshold = {result.threshold:.2f}",
    )
    axes[0].set_title(f"{title_prefix} - Spektrum Frekuensi Asli & Threshold")
    axes[0].set_ylabel("Magnitudo")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(freqs_pos, mag_filt, linewidth=0.7, color="tab:green", label="|FFT(Terfilter)|")
    axes[1].set_title(f"{title_prefix} - Spektrum Frekuensi Setelah Eliminasi Noise")
    axes[1].set_xlabel("Frekuensi (Hz)")
    axes[1].set_ylabel("Magnitudo")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close(fig)


# =============================================================================
# 5. EKSEKUSI EKSPERIMEN & PERBANDINGAN DENGAN JURNAL
# =============================================================================

def print_report(name: str, result: FilterResult) -> None:
    """Mencetak ringkasan parameter dan metrik evaluasi."""
    print(f"\n=== {name} ===")
    print(f"Sample Rate               : {result.sample_rate} Hz")
    print(f"Jumlah Sampel             : {len(result.raw_signal)}")
    print(f"Rata-rata Magnitudo FFT   : {result.mean_magnitude:.4f}")
    print(f"Nilai Threshold           : {result.threshold:.4f}")
    print(f"Koefisien FFT Dieliminasi : {result.removed_ratio * 100:.2f}%")
    print(f"Rasio Energi Tersisa      : {result.metrics['energy_retention_ratio'] * 100:.2f}%")
    if result.metrics["snr_before_db"] is not None:
        print(f"SNR Sebelum Filter        : {result.metrics['snr_before_db']:.2f} dB")
        print(f"SNR Sesudah Filter        : {result.metrics['snr_after_db']:.2f} dB")
        print(f"Peningkatan SNR (Delta)   : {result.metrics['snr_improvement_db']:+.2f} dB")
        print(f"MSE Sebelum -> Sesudah    : {result.metrics['mse_before']:.6f} -> {result.metrics['mse_after']:.6f}")
        print(f"Korelasi dgn Sinyal Bersih: {result.metrics['pearson_corr_with_clean']:.4f}")


def run_experiment(
    output_dir: str = "output_replikasi_fft",
    threshold_factor: float = 1.0,
    input_wav: Optional[str] = None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    if input_wav:
        sr, noisy = load_wav_file(input_wav)
        res = fft_noise_reduction(noisy, sr, threshold_factor=threshold_factor)
        save_wav_file(os.path.join(output_dir, "custom_filtered.wav"), sr, res.filtered_signal)
        plot_time_domain_comparison(
            res, "Custom WAV", os.path.join(output_dir, "custom_waveform.png")
        )
        plot_frequency_spectrum(
            res, "Custom WAV", os.path.join(output_dir, "custom_spectrum.png")
        )
        print_report(f"Custom File ({input_wav})", res)
        return

    # Skenario 1: Meniru Gambar 4 (suara + noise kipas angin)
    sr1, clean1, noisy1 = generate_synthetic_sample_1()
    res1 = fft_noise_reduction(
        noisy1, sr1, threshold_factor=threshold_factor, clean_reference=clean1
    )
    save_wav_file(os.path.join(output_dir, "sampel1_asli_noisy.wav"), sr1, noisy1)
    save_wav_file(os.path.join(output_dir, "sampel1_hasil_fft.wav"), sr1, res1.filtered_signal)
    plot_time_domain_comparison(
        res1, "Sampel 1 (Noise Kipas Angin)", os.path.join(output_dir, "sampel1_waveform.png")
    )
    plot_frequency_spectrum(
        res1, "Sampel 1 (Noise Kipas Angin)", os.path.join(output_dir, "sampel1_spectrum.png")
    )
    print_report("Sampel 1 - Noise Kipas Angin (Replikasi Gambar 4)", res1)

    # Skenario 2: Meniru Gambar 5 (suara + noise kondisi ramai)
    sr2, clean2, noisy2 = generate_synthetic_sample_2()
    res2 = fft_noise_reduction(
        noisy2, sr2, threshold_factor=threshold_factor, clean_reference=clean2
    )
    save_wav_file(os.path.join(output_dir, "sampel2_asli_noisy.wav"), sr2, noisy2)
    save_wav_file(os.path.join(output_dir, "sampel2_hasil_fft.wav"), sr2, res2.filtered_signal)
    plot_time_domain_comparison(
        res2, "Sampel 2 (Kondisi Ramai)", os.path.join(output_dir, "sampel2_waveform.png")
    )
    plot_frequency_spectrum(
        res2, "Sampel 2 (Kondisi Ramai)", os.path.join(output_dir, "sampel2_spectrum.png")
    )
    print_report("Sampel 2 - Kondisi Ramai (Replikasi Gambar 5)", res2)

    print(f"\nSeluruh output audio (.wav) dan grafik (.png) disimpan di folder: '{output_dir}'")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replikasi Penghilangan Noise Sinyal Suara dengan Metode FFT (Adhi et al., 2019)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path ke file .wav sendiri (jika kosong, akan menggunakan dataset sintetis replikasi).",
    )
    parser.add_argument(
        "--threshold-factor",
        type=float,
        default=1.0,
        help="Faktor pengali rata-rata magnitudo FFT untuk menentukan threshold (default: 1.0).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output_replikasi_fft",
        help="Folder tujuan penyimpanan grafik (.png) dan audio (.wav).",
    )
    args = parser.parse_args()
    run_experiment(
        output_dir=args.output_dir,
        threshold_factor=args.threshold_factor,
        input_wav=args.input,
    )


if __name__ == "__main__":
    main()
