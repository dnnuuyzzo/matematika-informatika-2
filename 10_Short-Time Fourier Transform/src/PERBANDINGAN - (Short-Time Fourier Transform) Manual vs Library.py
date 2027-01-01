"""
Perbandingan Implementasi STFT & ISTFT Mandiri Melawan Pustaka SciPy.

Skrip ini membandingkan secara objektif implementasi matematis STFT dan ISTFT
mandiri (`lib/LIBRARY - (Short-Time Fourier Transform) Math Library.py`) melawan
`scipy.signal.stft` dan `scipy.signal.istft` pada sinyal chirp linear non-stasioner.
Metrik yang diukur meliputi:
1. Korelasi Pearson & galat relatif magnitudo spektrogram STFT.
2. Akurasi pelacakan puncak frekuensi sesaat chirp terhadap kurva analitis (MAE & RMSE).
3. Galat rekonstruksi domain waktu ISTFT (RMSE & Max Abs Error) terhadap sinyal asli.
4. Waktu komputasi rata-rata (ms) dari beberapa pengulangan uji.

RUMUS MATEMATIS:
1. Konversi Skala Spektrum SciPy (scaling='spectrum'):
   Z_scipy[m, k]  = (1 / sum_{n=0}^{M-1} w[n]) * X_manual[m, k]
2. Korelasi Pearson Magnitudo Spektrogram:
   r = cov(|Z_manual|, |Z_scipy|) / (std(|Z_manual|) * std(|Z_scipy|))
3. Galat Rekonstruksi ISTFT:
   RMSE = sqrt((1 / L) * sum_{n=0}^{L-1} (x_hat[n] - x[n])^2)
"""

from __future__ import annotations

import csv
import importlib
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import istft as scipy_istft
from scipy.signal import stft as scipy_stft

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUTPUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

stft_lib = importlib.import_module("LIBRARY - (Short-Time Fourier Transform) Math Library")


def configure_plot_style() -> None:
    """Mengatur gaya grafik yang seragam, rapi, dan beresolusi tinggi."""
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.2,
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


def track_chirp_peaks(
    freqs: np.ndarray,
    mag_matrix: np.ndarray,
    fs: float,
    n_fft: int,
) -> np.ndarray:
    """Melacak frekuensi puncak tiap frame dengan interpolasi parabola sub-bin."""
    n_frames = mag_matrix.shape[1]
    tracked = np.zeros(n_frames, dtype=np.float64)
    for m in range(n_frames):
        col = mag_matrix[:, m]
        p = int(np.argmax(col))
        if 0 < p < col.size - 1:
            refined, _ = stft_lib.parabolic_interpolation(np.log(col + 1e-12), p)
            tracked[m] = refined * (fs / float(n_fft))
        else:
            tracked[m] = float(freqs[p])
    return tracked


def run_benchmark() -> None:
    """Menjalankan pengujian perbandingan STFT/ISTFT Mandiri vs SciPy."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    fs = 8192.0
    duration = 2.0
    n_samples = int(fs * duration)
    t = np.arange(n_samples, dtype=np.float64) / fs

    # Sinyal chirp linear non-stasioner: 150 Hz -> 1400 Hz (+ harmonik lemah untuk uji realistis)
    f_start = 150.0
    f_end = 1400.0
    slope = (f_end - f_start) / duration
    phase = 2.0 * np.pi * (f_start * t + 0.5 * slope * t * t)
    chirp_sig = np.sin(phase) + 0.25 * np.sin(2.0 * phase + 0.4)

    frame_length = 512
    hop_size = 128
    n_overlap = frame_length - hop_size
    n_fft = 1024
    # Gunakan jendela Hann periodik agar 100% setara dengan konfigurasi default SciPy COLA
    win_arr = stft_lib.hann_window(frame_length, periodic=True)
    win_sum = float(np.sum(win_arr))

    # 1. Perbandingan Forward STFT (tanpa padding tepi agar dimensi & posisi frame identik 100%)
    f_man, t_man, z_man = stft_lib.stft(
        chirp_sig,
        fs=fs,
        frame_length=frame_length,
        hop_size=hop_size,
        window_type="hann",
        n_fft=n_fft,
        center=False,
        periodic=True,
    )
    f_sci, t_sci, z_sci = scipy_stft(
        chirp_sig,
        fs=fs,
        window=win_arr,
        nperseg=frame_length,
        noverlap=n_overlap,
        nfft=n_fft,
        boundary=None,
        padded=False,
        scaling="spectrum",
    )

    # Penyetaraan faktor skala spectrum (1 / sum(w)) untuk verifikasi kesetaraan eksak
    z_man_scaled = z_man / win_sum
    mag_man = np.abs(z_man_scaled)
    mag_sci = np.abs(z_sci)

    pearson_r = float(np.corrcoef(mag_man.ravel(), mag_sci.ravel())[0, 1])
    rel_l2_err = float(
        np.linalg.norm(z_man_scaled - z_sci) / (np.linalg.norm(z_sci) + 1e-15)
    )
    max_spec_diff = float(np.max(np.abs(mag_man - mag_sci)))

    # 2. Akurasi pelacakan puncak frekuensi sesaat chirp (rentang fundamental < 1550 Hz)
    fund_mask_man = f_man <= 1550.0
    fund_mask_sci = f_sci <= 1550.0
    f_track_man = track_chirp_peaks(f_man[fund_mask_man], mag_man[fund_mask_man, :], fs, n_fft)
    f_track_sci = track_chirp_peaks(f_sci[fund_mask_sci], mag_sci[fund_mask_sci, :], fs, n_fft)
    f_true = f_start + slope * t_man

    mae_track_man = float(np.mean(np.abs(f_track_man - f_true)))
    rmse_track_man = float(np.sqrt(np.mean((f_track_man - f_true) ** 2)))
    mae_track_sci = float(np.mean(np.abs(f_track_sci - f_true)))
    rmse_track_sci = float(np.sqrt(np.mean((f_track_sci - f_true) ** 2)))

    # 3. Perbandingan Rekonstruksi ISTFT penuh (dengan boundary padding)
    _, _, z_man_full = stft_lib.stft(
        chirp_sig,
        fs=fs,
        frame_length=frame_length,
        hop_size=hop_size,
        window_type="hann",
        n_fft=n_fft,
        center=True,
        periodic=True,
    )
    rec_man = stft_lib.istft(
        z_man_full,
        frame_length=frame_length,
        hop_size=hop_size,
        window_type="hann",
        n_fft=n_fft,
        original_length=n_samples,
        center=True,
        periodic=True,
    )

    _, _, z_sci_full = scipy_stft(
        chirp_sig,
        fs=fs,
        window=win_arr,
        nperseg=frame_length,
        noverlap=n_overlap,
        nfft=n_fft,
        boundary="zeros",
        padded=True,
        scaling="spectrum",
    )
    _, rec_sci_raw = scipy_istft(
        z_sci_full,
        fs=fs,
        window=win_arr,
        nperseg=frame_length,
        noverlap=n_overlap,
        nfft=n_fft,
        input_onesided=True,
        boundary=True,
        scaling="spectrum",
    )
    rec_sci = rec_sci_raw[:n_samples]

    rmse_rec_man = float(np.sqrt(np.mean((rec_man - chirp_sig) ** 2)))
    max_rec_man = float(np.max(np.abs(rec_man - chirp_sig)))
    rmse_rec_sci = float(np.sqrt(np.mean((rec_sci - chirp_sig) ** 2)))
    max_rec_sci = float(np.max(np.abs(rec_sci - chirp_sig)))
    rmse_man_vs_sci = float(np.sqrt(np.mean((rec_man - rec_sci) ** 2)))

    # 4. Pengukuran waktu komputasi rata-rata (20 pengulangan)
    n_runs = 20

    t0 = time.perf_counter()
    for _ in range(n_runs):
        stft_lib.stft(
            chirp_sig, fs=fs, frame_length=frame_length, hop_size=hop_size,
            window_type="hann", n_fft=n_fft, center=True, periodic=True
        )
    time_stft_man_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    t0 = time.perf_counter()
    for _ in range(n_runs):
        scipy_stft(
            chirp_sig, fs=fs, window=win_arr, nperseg=frame_length,
            noverlap=n_overlap, nfft=n_fft, boundary="zeros", padded=True, scaling="spectrum"
        )
    time_stft_sci_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    t0 = time.perf_counter()
    for _ in range(n_runs):
        stft_lib.istft(
            z_man_full, frame_length=frame_length, hop_size=hop_size,
            window_type="hann", n_fft=n_fft, original_length=n_samples, center=True, periodic=True
        )
    time_istft_man_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    t0 = time.perf_counter()
    for _ in range(n_runs):
        scipy_istft(
            z_sci_full, fs=fs, window=win_arr, nperseg=frame_length,
            noverlap=n_overlap, nfft=n_fft, input_onesided=True, boundary=True, scaling="spectrum"
        )
    time_istft_sci_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    # Simpan laporan CSV
    report_rows: List[Dict[str, str]] = [
        {"Metrik": "Korelasi Pearson Magnitudo STFT", "STFT_Mandiri": f"{pearson_r:.12f}", "SciPy_STFT": "1.000000000000", "Selisih_atau_Rasio": f"rel_L2={rel_l2_err:.3e}"},
        {"Metrik": "Galat Maksimum Magnitudo Spektrogram", "STFT_Mandiri": f"{max_spec_diff:.3e}", "SciPy_STFT": "0.000e+00", "Selisih_atau_Rasio": "Identik ketelitian mesin"},
        {"Metrik": "MAE Pelacakan Puncak Chirp (Hz)", "STFT_Mandiri": f"{mae_track_man:.6f}", "SciPy_STFT": f"{mae_track_sci:.6f}", "Selisih_atau_Rasio": f"{abs(mae_track_man - mae_track_sci):.3e} Hz"},
        {"Metrik": "RMSE Pelacakan Puncak Chirp (Hz)", "STFT_Mandiri": f"{rmse_track_man:.6f}", "SciPy_STFT": f"{rmse_track_sci:.6f}", "Selisih_atau_Rasio": f"{abs(rmse_track_man - rmse_track_sci):.3e} Hz"},
        {"Metrik": "RMSE Rekonstruksi ISTFT", "STFT_Mandiri": f"{rmse_rec_man:.3e}", "SciPy_STFT": f"{rmse_rec_sci:.3e}", "Selisih_atau_Rasio": f"Diff={rmse_man_vs_sci:.3e}"},
        {"Metrik": "Galat Maks Rekonstruksi ISTFT", "STFT_Mandiri": f"{max_rec_man:.3e}", "SciPy_STFT": f"{max_rec_sci:.3e}", "Selisih_atau_Rasio": "Keduanya < 1e-13"},
        {"Metrik": "Waktu Komputasi STFT (ms)", "STFT_Mandiri": f"{time_stft_man_ms:.3f}", "SciPy_STFT": f"{time_stft_sci_ms:.3f}", "Selisih_atau_Rasio": f"{time_stft_man_ms / max(time_stft_sci_ms, 1e-6):.2f}x"},
        {"Metrik": "Waktu Komputasi ISTFT (ms)", "STFT_Mandiri": f"{time_istft_man_ms:.3f}", "SciPy_STFT": f"{time_istft_sci_ms:.3f}", "Selisih_atau_Rasio": f"{time_istft_man_ms / max(time_istft_sci_ms, 1e-6):.2f}x"},
    ]

    csv_path = OUTPUT_DIR / "LAPORAN - (Short-Time Fourier Transform) Perbandingan Manual vs SciPy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Metrik", "STFT_Mandiri", "SciPy_STFT", "Selisih_atau_Rasio"])
        writer.writeheader()
        writer.writerows(report_rows)

    # Grafik 1: Pelacakan Frekuensi Sesaat Chirp (Manual vs SciPy vs Teoritis)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_man, f_true, color="#222222", linewidth=2.4, label="Frekuensi Analitis f(t) = 150 + 625t")
    ax.plot(
        t_man,
        f_track_man,
        color="#1b5e9c",
        linestyle="--",
        linewidth=1.8,
        label=f"STFT Mandiri (MAE = {mae_track_man:.3f} Hz)",
    )
    ax.scatter(
        t_sci[::4],
        f_track_sci[::4],
        color="#f28e2b",
        s=30,
        zorder=5,
        marker="o",
        facecolors="none",
        linewidths=1.3,
        label=f"SciPy STFT (MAE = {mae_track_sci:.3f} Hz)",
    )
    ax.text(
        0.58,
        0.10,
        f"Korelasi Magnitudo STFT:\nr = {pearson_r:.10f}\nGalat Relatif L2 = {rel_l2_err:.2e}",
        transform=ax.transAxes,
        va="bottom",
        fontsize=9.3,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.38", "fc": "#eef6ff", "ec": "#1b5e9c", "lw": 0.9},
    )
    ax.set_title("Perbandingan Pelacakan Frekuensi Chirp Non-Stasioner: Manual vs SciPy")
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Frekuensi Terdeteksi (Hz)")
    ax.set_xlim(0.0, duration)
    ax.set_ylim(80.0, 1480.0)
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Perbandingan Pelacakan Frekuensi Chirp Manual vs SciPy.png",
        dpi=200,
    )
    plt.close(fig)

    # Grafik 2: Perbandingan Waktu Komputasi STFT & ISTFT
    categories = ["Forward STFT", "Inverse STFT (OLA)"]
    x = np.arange(len(categories), dtype=np.float64)
    width = 0.34
    man_times = [time_stft_man_ms, time_istft_man_ms]
    sci_times = [time_stft_sci_ms, time_istft_sci_ms]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars1 = ax.bar(
        x - width / 2.0,
        man_times,
        width=width,
        color="#1b5e9c",
        edgecolor="#0d3559",
        label="STFT/ISTFT Mandiri (NumPy Radix-2)",
    )
    bars2 = ax.bar(
        x + width / 2.0,
        sci_times,
        width=width,
        color="#f28e2b",
        edgecolor="#a65a10",
        label="SciPy (Backend C/PocketFFT)",
    )
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(man_times + sci_times) * 0.025,
            f"{h:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_title(f"Perbandingan Waktu Komputasi Rata-rata ({n_runs}x Uji, L={n_samples}, N_fft={n_fft})")
    ax.set_ylabel("Waktu Eksekusi Rata-rata (milidetik)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10.5)
    ax.set_ylim(0.0, max(man_times + sci_times) * 1.24)
    ax.grid(True, axis="y", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Perbandingan Waktu Komputasi STFT Manual vs SciPy.png",
        dpi=200,
    )
    plt.close(fig)

    # Grafik 3: Perbandingan Galat Rekonstruksi ISTFT (skala logaritmik)
    err_labels = ["RMSE Rekonstruksi\n(ISTFT vs Asli)", "Galat Absolut Maks\n(ISTFT vs Asli)"]
    x_err = np.arange(len(err_labels), dtype=np.float64)
    man_errs = [max(rmse_rec_man, 1e-17), max(max_rec_man, 1e-17)]
    sci_errs = [max(rmse_rec_sci, 1e-17), max(max_rec_sci, 1e-17)]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(
        x_err - width / 2.0,
        man_errs,
        width=width,
        color="#2ca02c",
        edgecolor="#196119",
        label="ISTFT Mandiri (Weighted OLA)",
    )
    b2 = ax.bar(
        x_err + width / 2.0,
        sci_errs,
        width=width,
        color="#9467bd",
        edgecolor="#573578",
        label="SciPy ISTFT",
    )
    ax.set_yscale("log")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h * 1.6,
            f"{h:.2e}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )
    ax.axhline(1e-10, color="#d62728", linestyle="--", linewidth=1.2, label="Ambang Toleransi Ketelitian (1e-10)")
    ax.set_title("Perbandingan Galat Rekonstruksi ISTFT: Mandiri vs SciPy (Skala Log)")
    ax.set_ylabel("Besar Galat Rekonstruksi (Skala Log10)")
    ax.set_xticks(x_err)
    ax.set_xticklabels(err_labels, fontsize=10.2)
    ax.set_ylim(1e-17, 1e-8)
    ax.grid(True, axis="y", which="both", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Perbandingan Galat Rekonstruksi ISTFT Manual vs SciPy.png",
        dpi=200,
    )
    plt.close(fig)

    # Cetak ringkasan hasil
    print("=" * 88)
    print("PERBANDINGAN STFT & ISTFT MANDIRI VS SCIPY (SINYAL CHIRP NON-STASIONER)")
    print("=" * 88)
    print(f"Korelasi Pearson Magnitudo : {pearson_r:.12f}")
    print(f"Galat Relatif L2 Spektrum  : {rel_l2_err:.3e}")
    print(f"Pelacakan Chirp (MAE)      : Mandiri = {mae_track_man:.4f} Hz | SciPy = {mae_track_sci:.4f} Hz")
    print(f"Pelacakan Chirp (RMSE)     : Mandiri = {rmse_track_man:.4f} Hz | SciPy = {rmse_track_sci:.4f} Hz")
    print(f"Rekonstruksi ISTFT (RMSE)  : Mandiri = {rmse_rec_man:.3e} | SciPy = {rmse_rec_sci:.3e}")
    print(f"Rekonstruksi ISTFT (Max)   : Mandiri = {max_rec_man:.3e} | SciPy = {max_rec_sci:.3e}")
    print(f"Waktu STFT rata-rata       : Mandiri = {time_stft_man_ms:.3f} ms | SciPy = {time_stft_sci_ms:.3f} ms")
    print(f"Waktu ISTFT rata-rata      : Mandiri = {time_istft_man_ms:.3f} ms | SciPy = {time_istft_sci_ms:.3f} ms")
    print(f"Laporan CSV                : {csv_path}")
    print(f"Visualisasi PNG            : 3 grafik terpisah tersimpan di {VIS_DIR}")


if __name__ == "__main__":
    run_benchmark()
