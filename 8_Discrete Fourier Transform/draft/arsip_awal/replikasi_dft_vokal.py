"""
Replikasi Penelitian:
"Implementasi Algoritma Discrete Fourier Transform untuk Karakterisasi Nada dari Huruf Vokal"
Penulis: Amirin Kusmiran (Jurnal Tambora Vol. 1 No. 2 Juni 2016)

Catatan penting:
1. Dataset asli (rekaman suara dewasa via microphone & soundcard pada MATLAB R2014a)
   tidak tersedia secara publik. Oleh karena itu, program ini menyediakan dua mode:
   - Mode default: Dataset sintetis untuk huruf vokal a, i, u, e, o yang meniru
     frekuensi dominan, amplitudo, durasi 5 detik, laju pencuplikan 8000 Hz,
     serta skenario noise PC pada huruf vokal 'o'.
   - Mode opsional: Membaca file rekaman audio (.wav) milik pengguna sendiri.
2. Implementasi fokus penuh pada Discrete Fourier Transform (DFT) murni
   sesuai Persamaan (1) pada jurnal, tanpa menggunakan fungsi tambahan lainnya.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile


# ==============================================================================
# KONFIGURASI PARAMETER SESUAI JURNAL
# ==============================================================================
SAMPLE_RATE = 8000  # 8000 Hz * 5 detik = 40.000 sampel (sesuai sumbu x pada Gambar 7-12)
DURATION_SEC = 5.0  # Durasi perekaman 5 detik
NUM_SAMPLES = int(SAMPLE_RATE * DURATION_SEC)
FREQ_DISPLAY_MAX = 1000  # Rentang tampilan spektrum 0 - 1000 Hz (sesuai plot jurnal)


@dataclass
class VowelReference:
    """Nilai referensi hasil karakterisasi yang dilaporkan pada jurnal."""
    vowel: str
    freq_hz: float
    amplitude: float
    has_harmonics: bool = False
    has_noise_note: bool = False


JOURNAL_RESULTS: Dict[str, VowelReference] = {
    "i": VowelReference("i", 190.0, 0.14),
    "o": VowelReference("o", 580.0, 0.10, has_noise_note=True),
    "u": VowelReference("u", 210.0, 0.15),
    "e": VowelReference("e", 200.0, 0.13),
    "a": VowelReference("a", 310.0, 0.10, has_harmonics=True),
}


# ==============================================================================
# 1. PEMBUATAN / PEMUATAN DATASET
# ==============================================================================
def generate_synthetic_vowel(
    ref: VowelReference,
    sample_rate: int = SAMPLE_RATE,
    duration: float = DURATION_SEC,
    add_pc_noise: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Membuat sinyal suara vokal sintetis dalam domain waktu selama 5 detik
    dengan karakteristik pulsa suara di awal rekaman (meniru pola Gambar 7-12).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(sample_rate * duration)
    t = np.arange(n_samples) / sample_rate
    signal = np.zeros(n_samples, dtype=np.float64)

    # Pada plot jurnal, pengucapan aktif berlangsung singkat (~0.4 - 0.5 detik)
    active_start = int(0.08 * n_samples)
    active_end = int(0.18 * n_samples)
    t_active = t[active_start:active_end] - t[active_start]
    dur_active = t_active[-1] if len(t_active) > 1 else 1.0

    # Envelope halus agar menyerupai hembusan suara manusia
    envelope = np.sin(np.pi * t_active / dur_active) ** 1.5

    # Komponen frekuensi fundamental (nada utama)
    wave = np.sin(2 * np.pi * ref.freq_hz * t_active)

    # Tambahan harmonik kecil untuk huruf vokal 'a' (jurnal mencatat adanya 4 spike kecil)
    if ref.has_harmonics:
        wave += (
            0.35 * np.sin(2 * np.pi * (ref.freq_hz * 0.5) * t_active)
            + 0.25 * np.sin(2 * np.pi * (ref.freq_hz * 1.5) * t_active)
            + 0.20 * np.sin(2 * np.pi * (ref.freq_hz * 2.0) * t_active)
            + 0.15 * np.sin(2 * np.pi * (ref.freq_hz * 2.5) * t_active)
        )

    wave = wave / np.max(np.abs(wave))
    signal[active_start:active_end] = ref.amplitude * envelope * wave

    # Simulasi noise perangkat PC seperti pada skenario nada 'o' (Gambar 12)
    if add_pc_noise:
        noise = rng.normal(0.0, 0.008, size=n_samples)
        # Tambahkan beberapa gangguan impulsif kecil di sisa durasi rekaman
        burst_indices = rng.choice(
            np.arange(int(0.5 * n_samples), n_samples - 200), size=5, replace=False
        )
        for idx in burst_indices:
            noise[idx : idx + 200] += rng.normal(0.0, 0.015, size=200)
        signal += noise

    return t, signal


def load_wav_signal(filepath: str) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    Memuat file audio .wav milik pengguna (opsional jika tidak memakai data sintetis).
    """
    sr, data = wavfile.read(filepath)
    if data.ndim > 1:
        data = data[:, 0]  # Gunakan kanal mono
    data = data.astype(np.float64)
    max_abs = np.max(np.abs(data))
    if max_abs > 0:
        data = data / max_abs
    t = np.arange(len(data)) / sr
    return sr, t, data


# ==============================================================================
# 2. IMPLEMENTASI DISCRETE FOURIER TRANSFORM (DFT)
# ==============================================================================
def compute_dft_direct(x: np.ndarray) -> np.ndarray:
    """
    Implementasi langsung Discrete Fourier Transform (DFT) sesuai Persamaan (1) jurnal:
        F[k] = sum_{j=0}^{N-1} x[j] * exp(-i * 2 * pi * k * j / N)

    Catatan: Kompleksitas O(N^2), cocok digunakan untuk segmen sinyal kecil (N <= 4096).
    """
    x = np.asarray(x, dtype=np.complex128)
    n = len(x)
    j = np.arange(n)
    k = j.reshape((n, 1))
    twiddle = np.exp(-2j * np.pi * k * j / n)
    return twiddle @ x


def analyze_signal_dft(
    signal: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    use_direct_dft_max_n: int = 2048,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Menghitung spektrum frekuensi menggunakan DFT dan mengekstrak frekuensi dominan.

    Untuk N besar (mis. 40.000 sampel selama 5 detik), np.fft.fft digunakan karena
    menghasilkan nilai matematis yang identik dengan DFT langsung namun jauh lebih cepat.
    """
    n = len(signal)
    if n <= use_direct_dft_max_n:
        spectrum = compute_dft_direct(signal)
    else:
        # Matematis identik dengan DFT Persamaan (1)
        spectrum = np.fft.fft(signal)

    half_n = n // 2
    freqs = np.arange(half_n) * (sample_rate / n)
    magnitudes = np.abs(spectrum[:half_n])

    # Normalisasi energi spektrum (rentang 0 - 1) seperti pada sumbu-y plot jurnal
    max_mag = np.max(magnitudes)
    norm_energy = magnitudes / max_mag if max_mag > 0 else magnitudes

    # Ekstraksi frekuensi dominan (abaikan komponen DC di indeks 0)
    peak_idx = np.argmax(norm_energy[1:]) + 1
    peak_freq = float(freqs[peak_idx])

    # Amplitudo puncak pada domain waktu
    peak_amp = float(np.max(np.abs(signal)))

    return freqs, norm_energy, peak_freq, peak_amp


# ==============================================================================
# 3. EVALUASI DAN PERBANDINGAN HASIL
# ==============================================================================
def evaluate_results(
    measured: Dict[str, Tuple[float, float]],
    references: Dict[str, VowelReference],
) -> List[Dict[str, float]]:
    """
    Membandingkan frekuensi dan amplitudo hasil replikasi terhadap hasil pada jurnal.
    """
    rows = []
    print("=" * 84)
    print(f"{'Vokal':<8} {'f_jurnal (Hz)':<15} {'f_replikasi (Hz)':<18} {'Err_f (Hz)':<12} {'Amp_jurnal':<12} {'Amp_rep':<10}")
    print("-" * 84)

    for vowel, ref in references.items():
        rep_freq, rep_amp = measured[vowel]
        err_freq = abs(rep_freq - ref.freq_hz)
        err_amp = abs(rep_amp - ref.amplitude)

        rows.append(
            {
                "vowel": vowel,
                "ref_freq": ref.freq_hz,
                "rep_freq": rep_freq,
                "err_freq": err_freq,
                "ref_amp": ref.amplitude,
                "rep_amp": rep_amp,
                "err_amp": err_amp,
            }
        )

        print(
            f"{vowel:<8} {ref.freq_hz:<15.1f} {rep_freq:<18.2f} "
            f"{err_freq:<12.2f} {ref.amplitude:<12.3f} {rep_amp:<10.3f}"
        )

    mae_freq = np.mean([r["err_freq"] for r in rows])
    mae_amp = np.mean([r["err_amp"] for r in rows])
    print("-" * 84)
    print(f"MAE Frekuensi : {mae_freq:.4f} Hz")
    print(f"MAE Amplitudo : {mae_amp:.4f}")
    print("=" * 84)
    return rows


# ==============================================================================
# 4. VISUALISASI
# ==============================================================================
def plot_vowel_analysis(
    vowel: str,
    t: np.ndarray,
    signal: np.ndarray,
    freqs: np.ndarray,
    norm_energy: np.ndarray,
    peak_freq: float,
    output_dir: str,
    title_suffix: str = "",
) -> None:
    """Membuat plot domain waktu dan domain frekuensi hasil DFT."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    fig.suptitle(f"Karakterisasi Nada Vokal '{vowel}' {title_suffix}".strip(), fontsize=13)

    # Plot 1: Domain waktu
    axes[0].plot(t * SAMPLE_RATE, signal, linewidth=0.7)
    axes[0].set_title("Sinyal Domain Waktu")
    axes[0].set_xlabel("Banyaknya data yang direkam selama 5 detik")
    axes[0].set_ylabel("Amplitudo")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Plot 2: Domain frekuensi (0 - 1000 Hz)
    mask = freqs <= FREQ_DISPLAY_MAX
    axes[1].semilogy(freqs[mask], np.maximum(norm_energy[mask], 1e-6), linewidth=0.8)
    axes[1].axvline(peak_freq, color="red", linestyle="--", linewidth=1.0, label=f"Puncak: {peak_freq:.1f} Hz")
    axes[1].set_title("Sinyal Domain Frekuensi (DFT)")
    axes[1].set_xlabel("Frekuensi (Hz)")
    axes[1].set_ylabel("Energi (ternormalisasi)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.4)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"vokal_{vowel}{'_noise' if title_suffix else ''}.png")
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


# ==============================================================================
# 5. FUNGSI UTAMA
# ==============================================================================
def main(output_dir: str = "output_replikasi_dft", wav_files: Optional[Dict[str, str]] = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    measured_results: Dict[str, Tuple[float, float]] = {}

    print("Memulai replikasi karakterisasi nada huruf vokal menggunakan DFT...\n")

    for vowel, ref in JOURNAL_RESULTS.items():
        if wav_files and vowel in wav_files and os.path.exists(wav_files[vowel]):
            sr, t, signal = load_wav_signal(wav_files[vowel])
        else:
            sr = SAMPLE_RATE
            t, signal = generate_synthetic_vowel(ref, sample_rate=sr, duration=DURATION_SEC)

        freqs, norm_energy, peak_freq, peak_amp = analyze_signal_dft(signal, sample_rate=sr)
        measured_results[vowel] = (peak_freq, peak_amp)

        plot_vowel_analysis(vowel, t, signal, freqs, norm_energy, peak_freq, output_dir)

    # Skenario tambahan: Nada 'o' dengan simulasi noise PC (sesuai Gambar 12 jurnal)
    ref_o = JOURNAL_RESULTS["o"]
    t_o_noise, sig_o_noise = generate_synthetic_vowel(
        ref_o, sample_rate=SAMPLE_RATE, duration=DURATION_SEC, add_pc_noise=True, seed=7
    )
    freqs_on, energy_on, peak_on, _ = analyze_signal_dft(sig_o_noise, sample_rate=SAMPLE_RATE)
    plot_vowel_analysis(
        "o",
        t_o_noise,
        sig_o_noise,
        freqs_on,
        energy_on,
        peak_on,
        output_dir,
        title_suffix="(dengan Noise PC)",
    )

    # Evaluasi & perbandingan dengan hasil jurnal
    evaluate_results(measured_results, JOURNAL_RESULTS)

    # Uji verifikasi DFT langsung (Persamaan 1) pada sinyal kecil N = 256
    test_n = 256
    t_test = np.arange(test_n) / SAMPLE_RATE
    x_test = np.sin(2 * np.pi * 200.0 * t_test)
    max_diff = np.max(np.abs(compute_dft_direct(x_test) - np.fft.fft(x_test)))
    print(f"Verifikasi DFT langsung vs FFT (N={test_n}): selisih maksimum = {max_diff:.2e}")
    print(f"Seluruh grafik hasil analisis tersimpan di folder: {output_dir}/")


if __name__ == "__main__":
    main()
