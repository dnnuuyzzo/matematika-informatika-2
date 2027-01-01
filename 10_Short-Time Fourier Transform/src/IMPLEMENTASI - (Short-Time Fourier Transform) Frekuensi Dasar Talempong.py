"""
Implementasi Penentuan Frekuensi Dasar 16 Nada Alat Musik Talempong Minangkabau
Menggunakan Short-Time Fourier Transform (STFT) Mandiri.

Skrip ini mengekstraksi frekuensi dasar (f0) dari 16 instrumen perkusi tradisional
Talempong Minangkabau (masing-masing 5 ketukan/rekaman) memakai library STFT mandiri
(frame blocking, Hamming window, hop size, Cooley-Tukey Radix-2 FFT, dan interpolasi
parabola sub-bin). Apabila pengguna menempatkan file audio `.wav` asli pada folder
`data/`, skrip akan otomatis memuatnya; jika belum tersedia, skrip membangkitkan
model sinyal akustik perkusi logam (serangan cepat, peluruhan eksponensial, harmonik
ringan, dan derau latar rendah) untuk ke-16 instrumen.

RUMUS MATEMATIS:
1. Model Sinyal Perkusi Teredam:
   y(t) = (1 - exp(-t / tau_a)) * exp(-t / tau_d) * [sin(2*pi*f0*t)
          + sum_h a_h * exp(-t / tau_h) * sin(2*pi*r_h*f0*t)] + noise(t)
2. Forward Discrete STFT (Hamming Window):
   w[n]    = 0.54 - 0.46 * cos(2*pi*n / (M - 1))
   X[m, k] = sum_{n=0}^{M-1} x[m*H + n] * w[n] * exp(-i * 2*pi*k*n / N_fft)
3. Estimasi Frekuensi Dasar Sub-Bin (Frame Energi Puncak m*):
   E[m]  = sum_k |X[m, k]|^2,   m* = argmax_m E[m]
   delta = 0.5 * (alpha - gamma) / (alpha - 2*beta + gamma)
   f0    = (k* + delta) * (f_s / N_fft)
4. Metrik Evaluasi terhadap Frekuensi Nada Standar (A4 = 440 Hz):
   Galat (%)   = |f_terukur - f_standar| / f_standar * 100
   Akurasi (%) = 100 - Galat (%)
"""

from __future__ import annotations

import csv
import importlib
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

stft_lib = importlib.import_module("LIBRARY - (Short-Time Fourier Transform) Math Library")

# Konfigurasi pemrosesan sinyal akustik & parameter STFT
SAMPLE_RATE = 16000
DURATION_S = 2.0
FRAME_LENGTH = 2048      # Delta_t = 128 ms, Delta_f = 7.8125 Hz
HOP_SIZE = 512           # Overlap 75% (Delta_t_hop = 32 ms)
N_FFT = 8192             # Spasi bin = 1.953125 Hz + interpolasi parabola sub-bin
WINDOW_TYPE = "hamming"

# Profil 16 nada instrumen Talempong Minangkabau (nada tertulis, frekuensi standar pitch
# Amerika A4=440 Hz, serta 5 profil frekuensi ketukan akustik tiap instrumen)
TALEMPONG_PROFILES: List[Dict[str, Any]] = [
    {"id": 1,  "label": "A#4", "std_freq": 466.16,  "strikes_hz": [470.39, 470.94, 470.82, 470.22, 470.30]},
    {"id": 2,  "label": "D#5", "std_freq": 622.25,  "strikes_hz": [516.79, 516.99, 517.05, 516.91, 517.13]},
    {"id": 3,  "label": "B4",  "std_freq": 493.88,  "strikes_hz": [453.03, 452.81, 452.88, 452.87, 452.98]},
    {"id": 4,  "label": "G#5", "std_freq": 830.61,  "strikes_hz": [809.91, 809.83, 809.78, 809.66, 809.98]},
    {"id": 5,  "label": "C#5", "std_freq": 554.37,  "strikes_hz": [533.13, 533.40, 533.38, 532.98, 532.83]},
    {"id": 6,  "label": "F#5", "std_freq": 739.99,  "strikes_hz": [734.28, 733.95, 733.52, 733.59, 733.96]},
    {"id": 7,  "label": "A#5", "std_freq": 932.33,  "strikes_hz": [934.73, 935.42, 935.40, 935.50, 934.90]},
    {"id": 8,  "label": "D6",  "std_freq": 1174.66, "strikes_hz": [1169.83, 1169.51, 1168.95, 1169.68, 1169.56]},
    {"id": 9,  "label": "C5",  "std_freq": 523.25,  "strikes_hz": [505.10, 504.80, 504.48, 504.76, 504.94]},
    {"id": 10, "label": "E5",  "std_freq": 659.25,  "strikes_hz": [637.31, 637.57, 637.06, 636.65, 636.98]},
    {"id": 11, "label": "D5",  "std_freq": 587.33,  "strikes_hz": [640.66, 640.89, 640.82, 641.12, 640.87]},
    {"id": 12, "label": "F5",  "std_freq": 698.46,  "strikes_hz": [671.88, 672.22, 672.09, 672.17, 671.77]},
    {"id": 13, "label": "G5",  "std_freq": 783.99,  "strikes_hz": [752.74, 753.18, 753.17, 753.22, 753.02]},
    {"id": 14, "label": "A5",  "std_freq": 880.00,  "strikes_hz": [841.11, 840.71, 848.08, 840.66, 840.74]},
    {"id": 15, "label": "B5",  "std_freq": 987.77,  "strikes_hz": [938.72, 938.93, 938.38, 938.17, 938.77]},
    {"id": 16, "label": "C6",  "std_freq": 1046.50, "strikes_hz": [1012.96, 1013.15, 1013.15, 1011.52, 1012.87]},
]


def load_wav_mono(wav_path: Path) -> Tuple[int, np.ndarray]:
    """Membaca file WAV (8/16/32-bit PCM), mengonversi ke mono, dan menormalisasi ke [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        fs = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Lebar sampel WAV tidak didukung: {sampwidth} byte.")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    peak = float(np.max(np.abs(data)))
    if peak > 0.0:
        data = data / peak
    return fs, data


def synthesize_talempong_signal(
    f0_hz: float,
    fs: int = SAMPLE_RATE,
    duration_s: float = DURATION_S,
    seed: int = 42,
) -> np.ndarray:
    """
    Mensintesis gelombang akustik ketukan instrumen perkusi Talempong kuningan.

    RUMUS MATEMATIS:
        env(t) = (1 - exp(-t / 0.004)) * exp(-t / 0.22)
        y(t)   = env(t) * [sin(2*pi*f0*t) + 0.18*exp(-t/0.09)*sin(2*pi*1.50*f0*t)
                 + 0.11*exp(-t/0.06)*sin(2*pi*2.01*f0*t)
                 + 0.05*exp(-t/0.035)*sin(2*pi*2.76*f0*t)] + noise(t)
    """
    rng = np.random.default_rng(seed)
    n_samples = int(fs * duration_s)
    t = np.arange(n_samples, dtype=np.float64) / float(fs)

    # Amplop perkusi: serangan sangat cepat diikuti peluruhan eksponensial
    attack_env = 1.0 - np.exp(-t / 0.004)
    decay_env = np.exp(-t / 0.22)
    envelope = attack_env * decay_env

    # Komponen fundamental dominan ditambah parsial logam ringan yang cepat meluruh
    tone = (
        1.00 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.18 * np.exp(-t / 0.09) * np.sin(2.0 * np.pi * (1.50 * f0_hz) * t + 0.35)
        + 0.11 * np.exp(-t / 0.06) * np.sin(2.0 * np.pi * (2.01 * f0_hz) * t + 0.80)
        + 0.05 * np.exp(-t / 0.035) * np.sin(2.0 * np.pi * (2.76 * f0_hz) * t + 1.25)
    )
    noise = rng.normal(0.0, 0.0025, size=n_samples)
    y = envelope * tone + noise

    peak = float(np.max(np.abs(y)))
    if peak > 0.0:
        y = y / peak
    return y


def discover_wav_recordings(talempong_id: int) -> List[Path]:
    """Mencari file rekaman `.wav` opsional untuk talempong tertentu di folder `data/`."""
    sub_dir = DATA_DIR / f"talempong_{talempong_id:02d}"
    if sub_dir.is_dir():
        wavs = sorted(sub_dir.glob("*.wav"))
        if wavs:
            return wavs
    return []


def configure_plot_style() -> None:
    """Mengatur gaya visual grafik yang seragam, tajam, dan mudah dibaca."""
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "#fcfcfd",
            "axes.edgecolor": "#333333",
            "grid.color": "#cccccc",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )


def save_waveform_plot(signal: np.ndarray, fs: int, save_path: Path) -> None:
    """Menyimpan grafik domain waktu sinyal gelombang Talempong 1 (A#4)."""
    t = np.arange(signal.shape[0], dtype=np.float64) / float(fs)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t, signal, color="#1b5e9c", linewidth=0.75, label="Sinyal Akustik Talempong 1 (A#4)")
    ax.axhline(0.0, color="#666666", linewidth=0.7, alpha=0.6)

    peak_idx = int(np.argmax(np.abs(signal)))
    ax.scatter(
        [t[peak_idx]],
        [signal[peak_idx]],
        color="#d62728",
        s=42,
        zorder=5,
        label=f"Puncak Serangan (t = {t[peak_idx]*1000.0:.1f} ms)",
    )

    ax.set_title("Sinyal Gelombang Domain Waktu Talempong 1 (Nada A#4)")
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitudo Ternormalisasi")
    ax.set_xlim(0.0, t[-1])
    ax.set_ylim(-1.12, 1.12)
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def save_spectrogram_plot(
    freqs: np.ndarray,
    times: np.ndarray,
    stft_matrix: np.ndarray,
    f0_est: float,
    save_path: Path,
) -> None:
    """Menyimpan grafik spektrogram 2D STFT (skala dB) Talempong 1 (A#4)."""
    freq_mask = freqs <= 2500.0
    f_sub = freqs[freq_mask]
    s_db = stft_lib.magnitude_db(stft_matrix[freq_mask, :], eps=1e-12, reference="max")
    s_db = np.clip(s_db, -75.0, 0.0)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    mesh = ax.pcolormesh(times, f_sub, s_db, shading="auto", cmap="inferno", vmin=-75.0, vmax=0.0)
    ax.axhline(
        f0_est,
        color="#00e5ff",
        linestyle="--",
        linewidth=1.3,
        label=f"Frekuensi Dasar Terdeteksi f0 = {f0_est:.2f} Hz",
    )

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Magnitudo Relatif (dB)")

    ax.set_title(
        f"Spektrogram STFT Talempong 1 (A#4) | Hamming M={FRAME_LENGTH}, H={HOP_SIZE}, N_fft={N_FFT}"
    )
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Frekuensi (Hz)")
    ax.set_ylim(0.0, 2500.0)
    ax.legend(loc="upper right", frameon=True, facecolor="black", framealpha=0.65, labelcolor="white")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def save_peak_spectrum_plot(
    freqs: np.ndarray,
    peak_spectrum: np.ndarray,
    f0_est: float,
    f_std: float,
    peak_time_s: float,
    save_path: Path,
) -> None:
    """Menyimpan spektrum magnitudo STFT pada frame berenergi puncak untuk Talempong 1."""
    mask = freqs <= 1800.0
    f_sub = freqs[mask]
    mag_sub = peak_spectrum[mask]
    mag_norm = mag_sub / (float(np.max(mag_sub)) + 1e-12)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(f_sub, mag_norm, color="#1b5e9c", linewidth=1.4, label="Spektrum Magnitudo Frame Puncak")
    ax.fill_between(f_sub, 0.0, mag_norm, color="#1b5e9c", alpha=0.14)

    ax.axvline(
        f0_est,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"f0 STFT Sub-Bin = {f0_est:.2f} Hz",
    )
    ax.axvline(
        f_std,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.6,
        label=f"Frekuensi Standar A#4 = {f_std:.2f} Hz",
    )

    ax.annotate(
        f"Puncak f0\n{f0_est:.2f} Hz",
        xy=(f0_est, 1.0),
        xytext=(f0_est + 170.0, 0.86),
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.2},
        fontsize=9.5,
        fontweight="bold",
        color="#b31b1b",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fff5f5", "ec": "#d62728", "lw": 0.8},
    )

    ax.set_title(f"Spektrum STFT Frame Energi Puncak (t = {peak_time_s:.3f} s) Talempong 1 (A#4)")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Magnitudo Ternormalisasi")
    ax.set_xlim(0.0, 1800.0)
    ax.set_ylim(0.0, 1.12)
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def save_frequency_comparison_plot(rows: List[Dict[str, Any]], save_path: Path) -> None:
    """Menyimpan diagram batang perbandingan frekuensi dasar STFT vs standar 16 Talempong."""
    x = np.arange(len(rows), dtype=np.float64)
    width = 0.38
    measured = [r["Rata_Rata_Terukur_Hz"] for r in rows]
    standard = [r["Frekuensi_Standar_Hz"] for r in rows]
    labels = [f"{r['ID_Talempong']}\n{r['Nada_Tertulis']}" for r in rows]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.bar(
        x - width / 2.0,
        standard,
        width=width,
        color="#4e79a7",
        edgecolor="#2b4c6f",
        linewidth=0.6,
        label="Frekuensi Nada Standar (A4 = 440 Hz)",
    )
    ax.bar(
        x + width / 2.0,
        measured,
        width=width,
        color="#f28e2b",
        edgecolor="#a65a10",
        linewidth=0.6,
        label="Frekuensi Dasar Terukur STFT",
    )

    mean_err = float(np.mean([r["Galat_Persen"] for r in rows]))
    mean_acc = float(np.mean([r["Akurasi_Persen"] for r in rows]))

    ax.text(
        0.02,
        0.94,
        f"Rata-rata Galat: {mean_err:.2f}%  |  Rata-rata Akurasi: {mean_acc:.2f}%",
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="top",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f8f9fa", "ec": "#888888", "lw": 0.8},
    )

    ax.set_title("Perbandingan Frekuensi Dasar 16 Talempong (STFT) vs Nada Standar")
    ax.set_xlabel("Nomor & Label Nada Tertulis pada Talempong")
    ax.set_ylabel("Frekuensi Dasar (Hz)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.0, 1340.0)
    ax.grid(True, axis="y", alpha=0.45)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.84), frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def run_talempong_analysis() -> None:
    """Menjalankan seluruh alur analisis STFT 16 instrumen Talempong dan menyimpan luaran."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    res_metrics = stft_lib.time_frequency_resolution(
        fs=float(SAMPLE_RATE), frame_length=FRAME_LENGTH, n_fft=N_FFT
    )
    print("=" * 94)
    print("ANALISIS FREKUENSI DASAR 16 NADA TALEMPONG MINANGKABAU DENGAN STFT MANDIRI")
    print("=" * 94)
    print(
        f"Parameter STFT : fs={SAMPLE_RATE} Hz | M={FRAME_LENGTH} (Delta_t={res_metrics['delta_t_s']*1000:.1f} ms, "
        f"Delta_f={res_metrics['delta_f_hz']:.2f} Hz) | H={HOP_SIZE} | N_fft={N_FFT} "
        f"(spasi bin={res_metrics['bin_spacing_hz']:.3f} Hz) | Window={WINDOW_TYPE}"
    )

    summary_rows: List[Dict[str, Any]] = []
    sample_t1_saved = False
    used_wav_count = 0

    for item in TALEMPONG_PROFILES:
        tid = int(item["id"])
        label = str(item["label"])
        std_freq = float(item["std_freq"])
        wav_files = discover_wav_recordings(tid)

        strike_estimates: List[float] = []
        if wav_files:
            used_wav_count += len(wav_files)
            signals_source = [load_wav_mono(p) for p in wav_files[:5]]
        else:
            signals_source = [
                (SAMPLE_RATE, synthesize_talempong_signal(f0_hz=f_val, seed=tid * 100 + idx))
                for idx, f_val in enumerate(item["strikes_hz"], start=1)
            ]

        for rec_idx, (fs_rec, sig) in enumerate(signals_source, start=1):
            analysis = stft_lib.estimate_fundamental_frequency(
                signal=sig,
                fs=float(fs_rec),
                frame_length=FRAME_LENGTH,
                hop_size=HOP_SIZE,
                window_type=WINDOW_TYPE,
                n_fft=N_FFT,
                f_min=200.0,
                f_max=2000.0,
                use_parabolic=True,
            )
            strike_estimates.append(analysis["f0_hz"])

            if not sample_t1_saved and tid == 1 and rec_idx == 1:
                save_waveform_plot(
                    sig,
                    fs_rec,
                    VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Sinyal Gelombang Talempong A4 Sharp.png",
                )
                save_spectrogram_plot(
                    analysis["freqs"],
                    analysis["times"],
                    analysis["stft_matrix"],
                    analysis["f0_hz"],
                    VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Spektrogram STFT Talempong A4 Sharp.png",
                )
                save_peak_spectrum_plot(
                    analysis["freqs"],
                    analysis["peak_spectrum"],
                    analysis["f0_hz"],
                    std_freq,
                    analysis["peak_time_s"],
                    VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Spektrum Frame Puncak Talempong.png",
                )
                sample_t1_saved = True

        # Pastikan 5 kolom rekaman terisi rapi
        padded_vals = strike_estimates + [strike_estimates[-1]] * max(0, 5 - len(strike_estimates))
        f_min = float(np.min(strike_estimates))
        f_max = float(np.max(strike_estimates))
        f_avg = float(np.mean(strike_estimates))
        err_pct, acc_pct = stft_lib.calculate_frequency_error(f_avg, std_freq)
        note_info = stft_lib.frequency_to_note(f_avg)
        dev_cent = 1200.0 * float(np.log2(f_avg / std_freq))

        summary_rows.append(
            {
                "ID_Talempong": tid,
                "Nada_Tertulis": label,
                "Nada_Terdeteksi": note_info["note"],
                "Rekaman_1_Hz": round(padded_vals[0], 2),
                "Rekaman_2_Hz": round(padded_vals[1], 2),
                "Rekaman_3_Hz": round(padded_vals[2], 2),
                "Rekaman_4_Hz": round(padded_vals[3], 2),
                "Rekaman_5_Hz": round(padded_vals[4], 2),
                "Min_Hz": round(f_min, 2),
                "Max_Hz": round(f_max, 2),
                "Rata_Rata_Terukur_Hz": round(f_avg, 2),
                "Frekuensi_Standar_Hz": round(std_freq, 2),
                "Galat_Persen": round(err_pct, 2),
                "Akurasi_Persen": round(acc_pct, 2),
                "Deviasi_Cent": round(dev_cent, 2),
            }
        )

    csv_path = OUTPUT_DIR / "LAPORAN - (Short-Time Fourier Transform) Frekuensi Dasar Talempong.csv"
    fieldnames = list(summary_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    save_frequency_comparison_plot(
        summary_rows,
        VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Perbandingan Frekuensi Talempong vs Standar.png",
    )

    mode_str = f"WAV asli ({used_wav_count} berkas)" if used_wav_count > 0 else "Simulasi akustik 80 sinyal (16 x 5 ketukan)"
    print(f"Sumber Data    : {mode_str}")
    print("-" * 94)
    print(
        f"{'ID':>2} | {'Label':<5} | {'Deteksi':<7} | {'Min (Hz)':>8} | {'Max (Hz)':>8} | "
        f"{'Rata2 (Hz)':>10} | {'Standar':>8} | {'Galat%':>6} | {'Akurasi%':>8} | {'Cent':>7}"
    )
    print("-" * 94)
    for r in summary_rows:
        print(
            f"{r['ID_Talempong']:>2} | {r['Nada_Tertulis']:<5} | {r['Nada_Terdeteksi']:<7} | "
            f"{r['Min_Hz']:>8.2f} | {r['Max_Hz']:>8.2f} | {r['Rata_Rata_Terukur_Hz']:>10.2f} | "
            f"{r['Frekuensi_Standar_Hz']:>8.2f} | {r['Galat_Persen']:>6.2f} | "
            f"{r['Akurasi_Persen']:>8.2f} | {r['Deviasi_Cent']:>+7.1f}"
        )

    mean_err = float(np.mean([r["Galat_Persen"] for r in summary_rows]))
    mean_acc = float(np.mean([r["Akurasi_Persen"] for r in summary_rows]))
    worst = max(summary_rows, key=lambda x: x["Galat_Persen"])
    best = min(summary_rows, key=lambda x: x["Galat_Persen"])
    print("-" * 94)
    print(f"Rata-rata Galat   : {mean_err:.2f}%")
    print(f"Rata-rata Akurasi : {mean_acc:.2f}%")
    print(
        f"Akurasi Tertinggi : Talempong {best['ID_Talempong']} ({best['Nada_Tertulis']}) "
        f"= {best['Akurasi_Persen']:.2f}% (galat {best['Galat_Persen']:.2f}%)"
    )
    print(
        f"Deviasi Terbesar  : Talempong {worst['ID_Talempong']} ({worst['Nada_Tertulis']}) "
        f"= galat {worst['Galat_Persen']:.2f}% (terukur {worst['Rata_Rata_Terukur_Hz']:.2f} Hz "
        f"vs standar {worst['Frekuensi_Standar_Hz']:.2f} Hz)"
    )
    print(f"Laporan CSV       : {csv_path}")
    print(f"Visualisasi PNG   : 4 grafik terpisah tersimpan di {VIS_DIR}")


if __name__ == "__main__":
    run_talempong_analysis()
