"""
Implementasi Deret Fourier: Pemodelan Sistem Pendengaran Manusia.

Skrip ini memodelkan respons sistem pendengaran manusia terhadap gelombang suara
gigi gergaji (sawtooth wave) berfrekuensi dasar f_0 = 5000 Hz (T = 0.0002 detik).
Karena koklea manusia hanya merespons rentang frekuensi 20 Hz hingga 20.000 Hz,
gelombang periodik masuk p(t) dihampiri oleh Deret Fourier berhingga q(t) dengan
orde maksimum n_max = floor(20000 * T) = 4 (harmonik 5, 10, 15, dan 20 kHz)
berdasarkan prinsip aproksimasi kuadrat terkecil (ruang L^2[0, T]).

RUMUS MATEMATIS:
1. Gelombang suara gigi gergaji pada satu periode [0, T):
       p(t) = A_0 + (2 * A / T) * (T / 2 - t),    T = 1 / f_0 = 0.0002 s
2. Koefisien Deret Fourier (integrasi numerik Simpson 1/3 mandiri):
       a_0 = (2 / T) * integral_0^T p(t) dt = 2 * A_0
       a_k = (2 / T) * integral_0^T p(t) * cos(2 * k * pi * t / T) dt = 0
       b_k = (2 / T) * integral_0^T p(t) * sin(2 * k * pi * t / T) dt = 2 * A / (k * pi)
3. Hampiran kuadrat terkecil dalam batas pendengaran (n_max = 4):
       q_4(t) = (2 * A / pi) * [sin(2*pi*t/T) + (1/2)*sin(4*pi*t/T)
                                + (1/3)*sin(6*pi*t/T) + (1/4)*sin(8*pi*t/T)]
4. Gelombang galat dan energi galat kuadrat (ISE, MSE, RMSE):
       e(t) = p(t) - q_n(t)
       ISE  = integral_0^T [p(t) - q_n(t)]^2 dt
       MSE  = ISE / T,    RMSE = sqrt(MSE)
"""

from __future__ import annotations

import csv
import importlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"

OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

fs_lib = importlib.import_module("LIBRARY - (Fourier Series) Math Library")


@dataclass
class HearingModelConfig:
    """Konfigurasi parameter fisis gelombang suara dan batas pendengaran manusia."""

    f0_hz: float = 5000.0
    amplitude: float = 1.0
    offset_a0: float = 0.0
    f_min_audible_hz: float = 20.0
    f_max_audible_hz: float = 20000.0
    n_subintervals: int = 2000
    max_order_analysis: int = 10

    @property
    def period(self) -> float:
        """Periode fundamental T = 1 / f_0 (detik)."""
        return 1.0 / self.f0_hz

    @property
    def max_audible_harmonic(self) -> int:
        """Orde harmonik maksimum n sedemikian hingga n * f_0 <= 20.000 Hz."""
        return int(math.floor(self.f_max_audible_hz * self.period))


def configure_plot_style() -> None:
    """Menetapkan gaya visualisasi konsisten dan mudah dibaca."""
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
            "grid.alpha": 0.32,
            "grid.linestyle": "--",
        }
    )


def save_wave_comparison_plot(
    t_ms: np.ndarray,
    p_vals: np.ndarray,
    q4_vals: np.ndarray,
    cfg: HearingModelConfig,
) -> Path:
    """Menyimpan grafik gelombang suara asli p(t) vs hampiran pendengaran q_4(t)."""
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_ms, p_vals, color="#1f4e79", linewidth=2.0, label="Gelombang Asli $p(t)$ (Gigi Gergaji)")
    ax.plot(
        t_ms,
        q4_vals,
        color="#d95f02",
        linewidth=2.2,
        linestyle="--",
        label=f"Hampiran Pendengaran $q_{{{cfg.max_audible_harmonic}}}(t)$ (5–20 kHz)",
    )
    ax.axhline(0.0, color="#666666", linewidth=0.8)
    ax.set_title("Gelombang Gigi Gergaji Asli vs Hampiran Deret Fourier Pendengaran ($n=4$)")
    ax.set_xlabel("Waktu $t$ (milidetik)")
    ax.set_ylabel("Simpangan Tekanan Suara (unit relatif)")
    ax.set_xlim(t_ms[0], t_ms[-1])
    ax.set_ylim(-1.35 * cfg.amplitude, 1.35 * cfg.amplitude)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    out_path = VIS_DIR / "VISUALISASI - (Fourier Series) Gelombang Asli vs Hampiran Pendengaran.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def save_error_wave_plot(
    t_ms: np.ndarray,
    error_vals: np.ndarray,
    rmse_4: float,
    ise_4: float,
) -> Path:
    """Menyimpan grafik gelombang galat e(t) = p(t) - q_4(t) pada domain waktu."""
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_ms, error_vals, color="#b2182b", linewidth=1.8, label="Galat $e(t) = p(t) - q_4(t)$")
    ax.fill_between(t_ms, error_vals, 0.0, color="#ef8a62", alpha=0.35, label="Kontribusi Energi Galat")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_title(f"Gelombang Galat Pendengaran $e(t)$ (RMSE = {rmse_4:.4f}, ISE = {ise_4:.3e})")
    ax.set_xlabel("Waktu $t$ (milidetik)")
    ax.set_ylabel("Amplitudo Galat $e(t)$")
    ax.set_xlim(t_ms[0], t_ms[-1])
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    out_path = VIS_DIR / "VISUALISASI - (Fourier Series) Gelombang Galat Pendengaran.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def save_ise_convergence_plot(
    orders: List[int],
    ise_values: List[float],
    rmse_values: List[float],
    audible_n: int,
) -> Path:
    """Menyimpan grafik penurunan energi galat kuadrat (ISE) terhadap orde harmonik n."""
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ise_micro = [val * 1e6 for val in ise_values]

    ax.plot(
        orders,
        ise_micro,
        marker="o",
        linewidth=2.2,
        markersize=7,
        color="#2b8cbe",
        label="Energi Galat $\\mathrm{ISE}(n) = \\int_0^T [p(t)-q_n(t)]^2\\,dt$",
    )
    ax.axvline(
        audible_n,
        color="#d95f02",
        linestyle="--",
        linewidth=1.8,
        label=f"Batas Pendengaran 20 kHz ($n = {audible_n}$)",
    )
    idx_aud = orders.index(audible_n)
    ax.scatter([audible_n], [ise_micro[idx_aud]], color="#d95f02", s=95, zorder=5)
    ax.annotate(
        f"$n={audible_n}$: ISE = {ise_values[idx_aud]:.2e}\nRMSE = {rmse_values[idx_aud]:.4f}",
        xy=(audible_n, ise_micro[idx_aud]),
        xytext=(audible_n + 1.0, ise_micro[idx_aud] + 0.25 * max(ise_micro)),
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff7ec", "edgecolor": "#d95f02"},
        fontsize=9.5,
    )

    ax.set_title("Penurunan Energi Galat Kuadrat (ISE) terhadap Jumlah Harmonik $n$")
    ax.set_xlabel("Jumlah Harmonik $n$")
    ax.set_ylabel("Energi Galat ISE ($\\times 10^{-6}$)")
    ax.set_xticks(orders)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    out_path = VIS_DIR / "VISUALISASI - (Fourier Series) Penurunan Energi Galat ISE.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def save_harmonic_spectrum_plot(
    harmonics: List[int],
    freqs_khz: List[float],
    amplitudes: List[float],
    audible_n: int,
) -> Path:
    """Menyimpan spektrum amplitudo harmonik c_k = |b_k| dengan batas ambang 20 kHz."""
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    colors = ["#1b9e77" if k <= audible_n else "#999999" for k in harmonics]

    bars = ax.bar(freqs_khz, amplitudes, width=2.8, color=colors, edgecolor="#222222", linewidth=0.9)
    line_cutoff = ax.axvline(
        20.0, color="#d95f02", linestyle="--", linewidth=1.8, label="Batas Atas Pendengaran (20 kHz)"
    )

    legend_handles = [
        line_cutoff,
        Patch(facecolor="#1b9e77", edgecolor="#222222", label="Harmonik Terdengar ($f_k \\leq 20$ kHz)"),
        Patch(facecolor="#999999", edgecolor="#222222", label="Harmonik Tak Terdengar ($f_k > 20$ kHz)"),
    ]

    for bar, amp in zip(bars, amplitudes):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            amp + 0.018,
            f"{amp:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
        )

    ax.set_title("Spektrum Amplitudo Harmonik Gelombang Gigi Gergaji ($f_0 = 5$ kHz)")
    ax.set_xlabel("Frekuensi Harmonik $f_k = k \\cdot f_0$ (kHz)")
    ax.set_ylabel("Amplitudo Harmonik $c_k = |b_k|$")
    ax.set_xticks(freqs_khz)
    ax.set_ylim(0.0, max(amplitudes) * 1.18)
    ax.grid(True, axis="y")
    ax.legend(handles=legend_handles, loc="upper right", frameon=True)
    fig.tight_layout()

    out_path = VIS_DIR / "VISUALISASI - (Fourier Series) Spektrum Amplitudo Harmonik.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def run_implementation() -> None:
    """Menjalankan simulasi lengkap sistem pendengaran manusia, ekspor CSV, dan grafik."""
    configure_plot_style()
    cfg = HearingModelConfig()
    T = cfg.period
    n_max = cfg.max_order_analysis
    n_aud = cfg.max_audible_harmonic

    # Definisi gelombang gigi gergaji p(t)
    p_func = lambda t: fs_lib.sawtooth_wave(t, amplitude=cfg.amplitude, period=T, offset=cfg.offset_a0)

    # 1. Perhitungan koefisien numerik Simpson 1/3 mandiri vs analitik eksak b_k = 2A/(k*pi)
    num_coeffs = fs_lib.compute_fourier_coefficients(
        p_func, period=T, n_harmonics=n_max, n_subintervals=cfg.n_subintervals, method="simpson"
    )
    exact_coeffs = fs_lib.sawtooth_exact_coefficients(n_max, amplitude=cfg.amplitude, offset=cfg.offset_a0)
    amplitudes, phases = fs_lib.compute_amplitude_phase(num_coeffs["ak"], num_coeffs["bk"])

    print("=" * 78)
    print("IMPLEMENTASI DERET FOURIER: MODEL SISTEM PENDENGARAN MANUSIA")
    print("=" * 78)
    print(f"Frekuensi dasar f_0          : {cfg.f0_hz:.1f} Hz (T = {T:.6f} s)")
    print(f"Rentang pendengaran manusia  : {cfg.f_min_audible_hz:.0f} - {cfg.f_max_audible_hz:.0f} Hz")
    print(f"Orde harmonik terdengar n_max: {n_aud} (5, 10, 15, 20 kHz)")
    print(f"Koefisien DC a_0 (numerik)   : {num_coeffs['a0']:.3e}")
    print("-" * 78)
    print(f"{'k':>3} | {'f_k (Hz)':>9} | {'b_k Numerik':>13} | {'b_k Eksak':>13} | {'|Selisih|':>11} | {'Status':>12}")
    print("-" * 78)

    coeff_rows: List[Dict[str, object]] = []
    for idx in range(n_max):
        k = idx + 1
        fk = k * cfg.f0_hz
        bk_num = num_coeffs["bk"][idx]
        bk_ex = exact_coeffs["bk"][idx]
        diff = abs(bk_num - bk_ex)
        status = "Terdengar" if k <= n_aud else "Ultrasonik"
        print(f"{k:>3} | {fk:>9.1f} | {bk_num:>13.8f} | {bk_ex:>13.8f} | {diff:>11.3e} | {status:>12}")
        coeff_rows.append(
            {
                "harmonik_k": k,
                "frekuensi_hz": fk,
                "ak_numerik": num_coeffs["ak"][idx],
                "bk_numerik": bk_num,
                "bk_eksak": bk_ex,
                "galat_absolut_bk": diff,
                "amplitudo_ck": amplitudes[idx],
                "fase_rad": phases[idx],
                "status_pendengaran": status,
            }
        )

    # 2. Evaluasi ISE, MSE, RMSE, SNR, dan rasio energi Parseval untuk n = 1..10
    print("-" * 78)
    print(f"{'n':>3} | {'ISE':>12} | {'MSE':>11} | {'RMSE':>10} | {'SNR (dB)':>9} | {'Energi (%)':>10}")
    print("-" * 78)

    orders = list(range(1, n_max + 1))
    ise_list: List[float] = []
    rmse_list: List[float] = []
    error_rows: List[Dict[str, object]] = []

    for n in orders:
        ak_sub = num_coeffs["ak"][:n]
        bk_sub = num_coeffs["bk"][:n]
        err = fs_lib.compute_error_metrics(
            p_func, period=T, a0=num_coeffs["a0"], ak=ak_sub, bk=bk_sub, n_subintervals=cfg.n_subintervals
        )
        pv = fs_lib.verify_parseval(
            p_func, period=T, a0=num_coeffs["a0"], ak=ak_sub, bk=bk_sub, n_subintervals=cfg.n_subintervals
        )
        ise_list.append(err["ise"])
        rmse_list.append(err["rmse"])
        print(
            f"{n:>3} | {err['ise']:>12.5e} | {err['mse']:>11.6f} | {err['rmse']:>10.6f} | "
            f"{err['snr_db']:>9.3f} | {100.0 * pv['energy_ratio']:>9.3f}%"
        )
        error_rows.append(
            {
                "orde_n": n,
                "frekuensi_maks_hz": n * cfg.f0_hz,
                "ise": err["ise"],
                "mse": err["mse"],
                "rmse": err["rmse"],
                "snr_db": err["snr_db"],
                "daya_waktu": pv["time_power"],
                "daya_frekuensi": pv["freq_power"],
                "persen_energi_tertangkap": 100.0 * pv["energy_ratio"],
            }
        )

    # 3. Simpan laporan CSV ke outputs/
    csv_coeff = OUT_DIR / "LAPORAN - (Fourier Series) Koefisien Harmonik Pendengaran.csv"
    with csv_coeff.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(coeff_rows[0].keys()))
        writer.writeheader()
        writer.writerows(coeff_rows)

    csv_err = OUT_DIR / "LAPORAN - (Fourier Series) Konvergensi Galat Pendengaran.csv"
    with csv_err.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(error_rows[0].keys()))
        writer.writeheader()
        writer.writerows(error_rows)

    # 4. Evaluasi gelombang pada 2 periode penuh [0, 2T] untuk visualisasi tajam
    t_grid = np.linspace(0.0, 2.0 * T, 1600, endpoint=False)
    t_ms = t_grid * 1000.0
    p_vals = np.array([p_func(float(t)) for t in t_grid], dtype=float)
    q4_vals = np.array(
        fs_lib.evaluate_fourier_series(
            t_grid.tolist(),
            num_coeffs["a0"],
            num_coeffs["ak"][:n_aud],
            num_coeffs["bk"][:n_aud],
            period=T,
        ),
        dtype=float,
    )
    e4_vals = p_vals - q4_vals

    # 5. Simpan 4 visualisasi terpisah
    p1 = save_wave_comparison_plot(t_ms, p_vals, q4_vals, cfg)
    p2 = save_error_wave_plot(t_ms, e4_vals, rmse_list[n_aud - 1], ise_list[n_aud - 1])
    p3 = save_ise_convergence_plot(orders, ise_list, rmse_list, n_aud)
    freqs_khz = [k * cfg.f0_hz / 1000.0 for k in orders]
    p4 = save_harmonic_spectrum_plot(orders, freqs_khz, amplitudes, n_aud)

    print("-" * 78)
    print(f"Laporan CSV tersimpan di : {csv_coeff.name}, {csv_err.name}")
    print(f"Visualisasi tersimpan    : {p1.name}")
    print(f"                           {p2.name}")
    print(f"                           {p3.name}")
    print(f"                           {p4.name}")
    print("=" * 78)


if __name__ == "__main__":
    run_implementation()
