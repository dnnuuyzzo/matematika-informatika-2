"""
Eksperimen Matematis Mandiri untuk Short-Time Fourier Transform (STFT).

Skrip ini menguji tiga sifat fundamental STFT secara eksperimental dan kuantitatif
menggunakan library STFT mandiri di folder `lib/`:
1. Skenario 1 - Analisis Sinyal Non-Stasioner:
   Membandingkan keterbatasan FFT global (hilangnya informasi lokasi waktu) melawan
   spektrogram STFT pada melodi bertingkat (200 Hz -> 500 Hz -> 800 Hz) dan sinyal
   chirp linear (100 Hz -> 900 Hz).
2. Skenario 2 - Prinsip Ketidakpastian Heisenberg-Gabor:
   Mendemonstrasikan trade-off resolusi waktu (Delta_t) vs frekuensi (Delta_f)
   pada tiga panjang jendela berbeda: M = 128, M = 512, dan M = 2048.
3. Skenario 3 - Kebocoran Spektral (Windowing) & Rekonstruksi Sempurna ISTFT:
   Membandingkan tingkat sidelobe jendela Rectangular, Hann, dan Hamming pada
   sinusoida non-bin-integer serta memverifikasi rekonstruksi STFT -> ISTFT
   (Weighted Overlap-Add) hingga ketelitian mesin (< 1e-13).

RUMUS MATEMATIS:
1. Sinyal Chirp Linear (frekuensi sesaat f(t) berubah linear terhadap waktu):
   f(t) = f_start + ((f_end - f_start) / T) * t
   phi(t) = 2*pi * (f_start * t + 0.5 * ((f_end - f_start) / T) * t^2)
   x_chirp(t) = sin(phi(t))
2. Prinsip Ketidakpastian Heisenberg-Gabor:
   Delta_t = M / f_s,   Delta_f = f_s / M,   Delta_t * Delta_f = 1
   Batas kontinu Gabor: sigma_t * sigma_f >= 1 / (4*pi)
3. Kebocoran Spektral & Rekonstruksi Weighted Overlap-Add:
   w_rect[n]    = 1
   w_hann[n]    = 0.5 * (1 - cos(2*pi*n / (M - 1)))
   w_hamming[n] = 0.54 - 0.46 * cos(2*pi*n / (M - 1))
   x_hat[n]     = (sum_m w[n - m*H] * Re(IFFT(X[m,.]))[n - m*H]) / (sum_m w^2[n - m*H])
"""

from __future__ import annotations

import csv
import importlib
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUTPUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

stft_lib = importlib.import_module("LIBRARY - (Short-Time Fourier Transform) Math Library")


def configure_plot_style() -> None:
    """Mengatur gaya visual grafik agar konsisten, tajam, dan tidak bertumpuk."""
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


def scenario_1_nonstationary_signals(records: List[Dict[str, str]]) -> None:
    """
    Skenario 1: Perbandingan FFT global vs STFT pada melodi bertingkat
    (200 Hz -> 500 Hz -> 800 Hz) dan sinyal chirp linear (100 Hz -> 900 Hz).
    """
    fs = 4096.0
    duration = 1.5
    n_samples = int(fs * duration)  # 6144 sampel
    t = np.arange(n_samples, dtype=np.float64) / fs

    # A. Melodi bertingkat 3 segmen masing-masing 0.5 detik
    step_signal = np.where(
        t < 0.5,
        np.sin(2.0 * np.pi * 200.0 * t),
        np.where(
            t < 1.0,
            np.sin(2.0 * np.pi * 500.0 * t),
            np.sin(2.0 * np.pi * 800.0 * t),
        ),
    )

    # FFT global tanpa jendela lokal (rectangular) menggunakan fft_radix2 mandiri
    n_fft_global = stft_lib.next_power_of_two(n_samples)
    padded_global = np.zeros(n_fft_global, dtype=np.float64)
    padded_global[:n_samples] = step_signal
    spec_global = np.abs(stft_lib.fft_radix2(padded_global)[: n_fft_global // 2 + 1])
    spec_global_norm = spec_global / (float(np.max(spec_global)) + 1e-12)
    freqs_global = np.arange(n_fft_global // 2 + 1, dtype=np.float64) * (fs / float(n_fft_global))

    # Plot 1A: FFT Global melodi bertingkat (hilang informasi waktu)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    mask_g = freqs_global <= 1220.0
    ax.plot(freqs_global[mask_g], spec_global_norm[mask_g], color="#1b5e9c", linewidth=1.35)
    ax.fill_between(freqs_global[mask_g], 0.0, spec_global_norm[mask_g], color="#1b5e9c", alpha=0.14)
    for f_mark in (200.0, 500.0, 800.0):
        ax.axvline(f_mark, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.text(f_mark, 1.03, f"{f_mark:.0f} Hz", color="#b31b1b", ha="center", fontweight="bold", fontsize=9.5)

    ax.text(
        0.695,
        0.92,
        "Keterbatasan FFT Global:\nKetiga puncak (200, 500,\n800 Hz) muncul bersamaan\ntanpa informasi kapan\ntiap frekuensi aktif.",
        transform=ax.transAxes,
        va="top",
        fontsize=9.1,
        bbox={"boxstyle": "round,pad=0.38", "fc": "#fff8e6", "ec": "#cc8800", "lw": 0.9},
    )
    ax.set_title("Spektrum FFT Global Sinyal Bertingkat (200 -> 500 -> 800 Hz)")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Magnitudo Ternormalisasi")
    ax.set_xlim(0.0, 1220.0)
    ax.set_ylim(0.0, 1.15)
    ax.grid(True, alpha=0.45)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Spektrum FFT Global Sinyal Bertingkat.png",
        dpi=200,
    )
    plt.close(fig)

    # Plot 1B: Spektrogram STFT melodi bertingkat
    f_step, t_step, z_step = stft_lib.stft(
        step_signal, fs=fs, frame_length=256, hop_size=32, window_type="hamming", n_fft=1024
    )
    db_step = np.clip(stft_lib.magnitude_db(z_step, reference="max"), -65.0, 0.0)
    mask_s = f_step <= 1100.0

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    mesh = ax.pcolormesh(t_step, f_step[mask_s], db_step[mask_s, :], shading="auto", cmap="viridis", vmin=-65.0, vmax=0.0)
    ax.axvline(0.5, color="white", linestyle=":", linewidth=1.1, alpha=0.85)
    ax.axvline(1.0, color="white", linestyle=":", linewidth=1.1, alpha=0.85)
    ax.text(0.25, 270.0, "200 Hz\n[0.0 - 0.5 s]", color="white", ha="center", fontweight="bold", fontsize=9.5)
    ax.text(0.75, 570.0, "500 Hz\n[0.5 - 1.0 s]", color="white", ha="center", fontweight="bold", fontsize=9.5)
    ax.text(1.25, 870.0, "800 Hz\n[1.0 - 1.5 s]", color="white", ha="center", fontweight="bold", fontsize=9.5)

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Magnitudo Relatif (dB)")
    ax.set_title("Spektrogram STFT Sinyal Bertingkat (Pelacakan Frekuensi vs Waktu)")
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Frekuensi (Hz)")
    ax.set_ylim(0.0, 1100.0)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Spektrogram STFT Sinyal Bertingkat.png",
        dpi=200,
    )
    plt.close(fig)

    # B. Sinyal Chirp Linear 100 Hz -> 900 Hz selama 1.5 detik
    f_start, f_end = 100.0, 900.0
    slope = (f_end - f_start) / duration
    phase_chirp = 2.0 * np.pi * (f_start * t + 0.5 * slope * t * t)
    chirp_signal = np.sin(phase_chirp)

    f_ch, t_ch, z_ch = stft_lib.stft(
        chirp_signal, fs=fs, frame_length=256, hop_size=32, window_type="hamming", n_fft=1024
    )
    db_ch = np.clip(stft_lib.magnitude_db(z_ch, reference="max"), -65.0, 0.0)
    f_true_inst = f_start + slope * t_ch

    # Evaluasi kesalahan pelacakan puncak chirp
    mag_ch = np.abs(z_ch)
    tracked_f = np.array([f_ch[int(np.argmax(mag_ch[:, m]))] for m in range(t_ch.size)])
    chirp_mae = float(np.mean(np.abs(tracked_f - f_true_inst)))

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    mask_c = f_ch <= 1150.0
    mesh = ax.pcolormesh(t_ch, f_ch[mask_c], db_ch[mask_c, :], shading="auto", cmap="magma", vmin=-65.0, vmax=0.0)
    ax.plot(
        t_ch,
        f_true_inst,
        color="#00e5ff",
        linestyle="--",
        linewidth=1.5,
        label=f"Frekuensi Sesaat Teoritis (MAE STFT = {chirp_mae:.2f} Hz)",
    )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Magnitudo Relatif (dB)")
    ax.set_title("Spektrogram STFT Sinyal Chirp Linear (100 Hz -> 900 Hz)")
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Frekuensi (Hz)")
    ax.set_ylim(0.0, 1150.0)
    ax.legend(loc="upper left", frameon=True, facecolor="black", framealpha=0.65, labelcolor="white")
    fig.tight_layout()
    fig.savefig(
        VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Spektrogram STFT Sinyal Chirp Linear.png",
        dpi=200,
    )
    plt.close(fig)

    records.append(
        {
            "Skenario": "Skenario 1 - Chirp Linear 100->900 Hz",
            "Konfigurasi": "Hamming M=256, H=32, N_fft=1024",
            "Metrik_Utama": f"MAE Pelacakan = {chirp_mae:.3f} Hz",
            "Catatan": "STFT melacak lintasan frekuensi sesaat secara kontinu",
        }
    )
    print(f"[Skenario 1] Sinyal bertingkat & chirp linear selesai | MAE pelacakan chirp = {chirp_mae:.3f} Hz")


def scenario_2_heisenberg_gabor(records: List[Dict[str, str]]) -> None:
    """
    Skenario 2: Pembuktian Prinsip Ketidakpastian Heisenberg-Gabor dengan tiga
    ukuran jendela berbeda (M = 128, M = 512, M = 2048) disimpan terpisah.
    """
    fs = 4096.0
    duration = 1.6
    t = np.arange(int(fs * duration), dtype=np.float64) / fs

    # Sinyal komposit: dua nada berdekatan (400 Hz & 445 Hz) + burst transien singkat di t=0.55s
    # + loncatan frekuensi di t=1.10s (200 Hz -> 720 Hz)
    two_close_tones = 0.65 * np.sin(2.0 * np.pi * 400.0 * t) + 0.65 * np.sin(2.0 * np.pi * 445.0 * t)
    transient_burst = 1.45 * np.exp(-0.5 * ((t - 0.55) / 0.006) ** 2) * np.sin(2.0 * np.pi * 950.0 * t)
    step_part = np.where(t < 1.10, 0.45 * np.sin(2.0 * np.pi * 200.0 * t), 0.45 * np.sin(2.0 * np.pi * 720.0 * t))
    composite_sig = two_close_tones + transient_burst + step_part

    configs = [
        (
            128,
            32,
            1024,
            "Jendela Kecil M=128 (Resolusi Waktu Tajam, Frekuensi Kabur)",
            "VISUALISASI - (Short-Time Fourier Transform) Heisenberg Gabor Jendela Kecil M128.png",
        ),
        (
            512,
            64,
            2048,
            "Jendela Sedang M=512 (Resolusi Waktu-Frekuensi Seimbang)",
            "VISUALISASI - (Short-Time Fourier Transform) Heisenberg Gabor Jendela Sedang M512.png",
        ),
        (
            2048,
            128,
            4096,
            "Jendela Besar M=2048 (Resolusi Frekuensi Tajam, Waktu Kabur)",
            "VISUALISASI - (Short-Time Fourier Transform) Heisenberg Gabor Jendela Besar M2048.png",
        ),
    ]

    for m_len, h_step, n_fft, subtitle, fname in configs:
        res_info = stft_lib.time_frequency_resolution(fs=fs, frame_length=m_len, n_fft=n_fft)
        freqs, times, z_mat = stft_lib.stft(
            composite_sig, fs=fs, frame_length=m_len, hop_size=h_step, window_type="hamming", n_fft=n_fft
        )
        db_mat = np.clip(stft_lib.magnitude_db(z_mat, reference="max"), -65.0, 0.0)
        mask = freqs <= 1250.0

        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        mesh = ax.pcolormesh(times, freqs[mask], db_mat[mask, :], shading="auto", cmap="inferno", vmin=-65.0, vmax=0.0)
        ax.axvline(0.55, color="#00e5ff", linestyle=":", linewidth=1.1, alpha=0.85, label="Transien Burst (t = 0.55 s)")
        ax.axvline(1.10, color="#76ff03", linestyle=":", linewidth=1.1, alpha=0.85, label="Transisi Nada (t = 1.10 s)")

        info_text = (
            f"Delta_t = {res_info['delta_t_s']*1000.0:.2f} ms\n"
            f"Delta_f = {res_info['delta_f_hz']:.2f} Hz\n"
            f"Delta_t * Delta_f = {res_info['time_freq_product']:.1f}"
        )
        ax.text(
            0.02,
            0.95,
            info_text,
            transform=ax.transAxes,
            va="top",
            fontsize=9.2,
            color="white",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "fc": "black", "ec": "#cccccc", "alpha": 0.7},
        )

        cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
        cbar.set_label("Magnitudo Relatif (dB)")
        ax.set_title(f"Heisenberg-Gabor: {subtitle}")
        ax.set_xlabel("Waktu (detik)")
        ax.set_ylabel("Frekuensi (Hz)")
        ax.set_ylim(0.0, 1250.0)
        ax.legend(loc="upper right", frameon=True, facecolor="black", framealpha=0.65, labelcolor="white")
        fig.tight_layout()
        fig.savefig(VIS_DIR / fname, dpi=200)
        plt.close(fig)

        records.append(
            {
                "Skenario": "Skenario 2 - Heisenberg-Gabor",
                "Konfigurasi": f"M={m_len}, H={h_step}, N_fft={n_fft}",
                "Metrik_Utama": f"Delta_t={res_info['delta_t_s']*1000:.2f} ms | Delta_f={res_info['delta_f_hz']:.2f} Hz",
                "Catatan": subtitle,
            }
        )
        print(
            f"[Skenario 2] M={m_len:4d} | Delta_t={res_info['delta_t_s']*1000:6.2f} ms | "
            f"Delta_f={res_info['delta_f_hz']:5.2f} Hz | Produk={res_info['time_freq_product']:.1f}"
        )


def scenario_3_window_leakage_and_istft(records: List[Dict[str, str]]) -> None:
    """
    Skenario 3: Pengaruh jenis jendela (Rectangular, Hann, Hamming) terhadap
    kebocoran spektral (sidelobe) dan verifikasi rekonstruksi sempurna STFT -> ISTFT.
    """
    fs = 4096.0
    m_len = 512
    n_fft = 4096  # Zero-padding tinggi untuk memperlihatkan struktur sidelobe secara mulus
    t_win = np.arange(m_len, dtype=np.float64) / fs
    # Frekuensi non-integer-bin: 252.0 Hz (tepat di tengah antara bin 31*8=248 Hz dan 32*8=256 Hz)
    f_test = 252.0
    tone = np.sin(2.0 * np.pi * f_test * t_win)
    freqs = np.arange(n_fft // 2 + 1, dtype=np.float64) * (fs / float(n_fft))

    window_specs = [
        ("rectangular", "Rectangular (Sidelobe Tinggi)", "#d62728", "-", 8.5),
        ("hann", "Hann (Peluruhan Cepat)", "#2ca02c", "--", 16.0),
        ("hamming", "Hamming (Sidelobe Pertama Terendah)", "#1b5e9c", "-.", 16.0),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    mask = (freqs >= 170.0) & (freqs <= 335.0)

    for w_key, w_label, color, lstyle, main_lobe_half_hz in window_specs:
        win = stft_lib.get_window(w_key, m_len)
        padded = np.zeros(n_fft, dtype=np.float64)
        padded[:m_len] = tone * win
        spec = np.abs(stft_lib.fft_radix2(padded)[: n_fft // 2 + 1])
        spec_db = 20.0 * np.log10((spec / (float(np.max(spec)) + 1e-12)) + 1e-12)
        spec_db = np.clip(spec_db, -95.0, 2.0)

        # Estimasi puncak sidelobe tertinggi tepat di luar main lobe masing-masing jendela
        side_mask = (np.abs(freqs - f_test) >= main_lobe_half_hz) & (np.abs(freqs - f_test) <= 120.0)
        peak_sidelobe_db = float(np.max(spec_db[side_mask]))

        ax.plot(
            freqs[mask],
            spec_db[mask],
            color=color,
            linestyle=lstyle,
            linewidth=1.55,
            label=f"{w_label} | Sidelobe maks: {peak_sidelobe_db:.1f} dB",
        )
        records.append(
            {
                "Skenario": "Skenario 3 - Kebocoran Spektral",
                "Konfigurasi": f"Window={w_key}, M={m_len}, f={f_test} Hz",
                "Metrik_Utama": f"Sidelobe maks = {peak_sidelobe_db:.2f} dB",
                "Catatan": "Semakin negatif nilai dB, semakin rendah kebocoran spektral",
            }
        )
        print(f"[Skenario 3 - Window] {w_key:11s} | Puncak sidelobe = {peak_sidelobe_db:6.2f} dB")

    ax.axvline(f_test, color="#444444", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.set_title("Perbandingan Kebocoran Spektral (Sidelobe): Rectangular vs Hann vs Hamming")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Magnitudo Relatif (dB)")
    ax.set_xlim(170.0, 335.0)
    ax.set_ylim(-92.0, 5.0)
    ax.grid(True, alpha=0.45)
    ax.legend(loc="lower center", frameon=True, framealpha=0.93)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Perbandingan Kebocoran Spektral Jendela.png",
        dpi=200,
    )
    plt.close(fig)

    # Bagian 3B: Verifikasi Rekonstruksi Sempurna STFT -> ISTFT (Weighted Overlap-Add)
    n_rec = 4096
    t_rec = np.arange(n_rec, dtype=np.float64) / fs
    sig_orig = (
        np.exp(-((t_rec - 0.5) ** 2) / 0.12)
        * (
            0.85 * np.sin(2.0 * np.pi * (180.0 * t_rec + 220.0 * t_rec * t_rec))
            + 0.45 * np.cos(2.0 * np.pi * 620.0 * t_rec)
        )
    )

    _, _, z_rec = stft_lib.stft(
        sig_orig, fs=fs, frame_length=256, hop_size=64, window_type="hamming", n_fft=512, center=True
    )
    sig_recon = stft_lib.istft(
        z_rec,
        frame_length=256,
        hop_size=64,
        window_type="hamming",
        n_fft=512,
        original_length=n_rec,
        center=True,
    )

    abs_err = np.abs(sig_recon - sig_orig)
    rmse_rec = float(np.sqrt(np.mean(abs_err ** 2)))
    max_err_rec = float(np.max(abs_err))

    # Zoom pada segmen representatif [0.42 s, 0.52 s] agar tumpang tindih kurva terlihat sangat jelas
    zoom_mask = (t_rec >= 0.42) & (t_rec <= 0.52)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_rec[zoom_mask], sig_orig[zoom_mask], color="#1b5e9c", linewidth=2.2, label="Sinyal Asli x[n]")
    ax.plot(
        t_rec[zoom_mask],
        sig_recon[zoom_mask],
        color="#f28e2b",
        linestyle="--",
        linewidth=1.5,
        label="Rekonstruksi ISTFT x_hat[n] (Weighted OLA)",
    )
    ax.text(
        0.02,
        0.94,
        f"Verifikasi Penuh ({n_rec} sampel):\nRMSE = {rmse_rec:.3e}\nGalat Maks = {max_err_rec:.3e}",
        transform=ax.transAxes,
        va="top",
        fontsize=9.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#eef8ee", "ec": "#2ca02c", "lw": 0.9},
    )
    ax.set_title("Verifikasi Rekonstruksi Sempurna STFT -> ISTFT (Zoom 0.42 s - 0.52 s)")
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitudo")
    ax.set_ylim(-1.45, 1.92)
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR / "VISUALISASI - (Short-Time Fourier Transform) Rekonstruksi Sempurna STFT ke ISTFT.png",
        dpi=200,
    )
    plt.close(fig)

    records.append(
        {
            "Skenario": "Skenario 3 - Rekonstruksi STFT->ISTFT",
            "Konfigurasi": "Hamming M=256, H=64, N_fft=512, center=True",
            "Metrik_Utama": f"RMSE={rmse_rec:.3e} | MaxErr={max_err_rec:.3e}",
            "Catatan": "Rekonstruksi eksak hingga ketelitian mesin",
        }
    )
    print(f"[Skenario 3 - ISTFT] Rekonstruksi penuh | RMSE = {rmse_rec:.3e} | MaxErr = {max_err_rec:.3e}")


def run_all_experiments() -> None:
    """Menjalankan seluruh skenario eksperimen matematis mandiri STFT."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    print("=" * 88)
    print("EKSPERIMEN MATEMATIS MANDIRI SHORT-TIME FOURIER TRANSFORM (STFT)")
    print("=" * 88)

    records: List[Dict[str, str]] = []
    scenario_1_nonstationary_signals(records)
    scenario_2_heisenberg_gabor(records)
    scenario_3_window_leakage_and_istft(records)

    csv_path = OUTPUT_DIR / "LAPORAN - (Short-Time Fourier Transform) Eksperimen Matematis Mandiri.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Skenario", "Konfigurasi", "Metrik_Utama", "Catatan"])
        writer.writeheader()
        writer.writerows(records)

    print("-" * 88)
    print(f"Ringkasan CSV     : {csv_path}")
    print(f"Visualisasi PNG   : 8 grafik terpisah tersimpan di {VIS_DIR}")


if __name__ == "__main__":
    run_all_experiments()
