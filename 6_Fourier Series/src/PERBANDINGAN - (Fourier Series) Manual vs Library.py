"""
Perbandingan Metode Perhitungan Koefisien Deret Fourier: Manual vs Library Standar.

Skrip ini membandingkan empat metode penentuan koefisien Deret Fourier (N = 1..30)
terhadap solusi analitis eksak dari dua fungsi uji (gelombang gigi gergaji
diskontinu dan gelombang segitiga kontinu):
1. Integrasi Simpson 1/3 Komposit Mandiri (`lib/`).
2. Integrasi Trapesium Komposit Mandiri (`lib/`).
3. Integrasi Kuadratur Adaptif `scipy.integrate.quad`.
4. Pendekatan Sampling Seragam `numpy.fft.rfft` (skala 2/M).

Metrik yang diukur meliputi galat maksimum absolut terhadap koefisien analitis
eksak, RMSE koefisien, serta waktu komputasi rata-rata (milidetik).

RUMUS MATEMATIS:
1. Integral Fourier eksak:
       a_k = (2 / T) * integral_0^T f(t) * cos(2 * pi * k * t / T) dt
       b_k = (2 / T) * integral_0^T f(t) * sin(2 * pi * k * t / T) dt
2. Aproksimasi DFT / RFFT dari M sampel seragam t_m = m * T / M:
       X[k] = sum_{m=0}^{M-1} f(t_m) * exp(-i * 2 * pi * k * m / M)
       a_k ~= +(2 / M) * Re(X[k]),    b_k ~= -(2 / M) * Im(X[k])
"""

from __future__ import annotations

import csv
import importlib
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"

OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

fs_lib = importlib.import_module("LIBRARY - (Fourier Series) Math Library")


def compute_with_scipy_quad(
    func: Callable[[float], float], period: float, n_harmonics: int
) -> Tuple[List[float], List[float]]:
    """Menghitung (a_k, b_k) memakai scipy.integrate.quad (Gauss-Kronrod adaptif)."""
    omega0 = 2.0 * math.pi / period
    ak: List[float] = []
    bk: List[float] = []
    for k in range(1, n_harmonics + 1):
        wk = k * omega0
        val_a, _ = quad(lambda t, w=wk: func(t) * math.cos(w * t), 0.0, period, limit=150)
        val_b, _ = quad(lambda t, w=wk: func(t) * math.sin(w * t), 0.0, period, limit=150)
        ak.append((2.0 / period) * val_a)
        bk.append((2.0 / period) * val_b)
    return ak, bk


def compute_with_numpy_rfft(
    func: Callable[[float], float], period: float, n_harmonics: int, n_samples: int = 2048
) -> Tuple[List[float], List[float]]:
    """Menghitung (a_k, b_k) memakai numpy.fft.rfft pada M titik sampel seragam."""
    # Sampling titik tengah t_m = (m + 0.5) * T / M untuk menghindari loncatan tepat di t = 0
    dt = period / n_samples
    t_vals = (np.arange(n_samples) + 0.5) * dt
    samples = np.array([func(float(t)) for t in t_vals], dtype=float)
    spec = np.fft.rfft(samples)

    # Koreksi pergeseran setengah langkah fase exp(-i * pi * k / M) akibat midpoint sampling
    ks = np.arange(1, n_harmonics + 1)
    phase_corr = np.exp(-1j * np.pi * ks / n_samples)
    corrected = spec[1 : n_harmonics + 1] * phase_corr

    ak = (2.0 / n_samples) * np.real(corrected)
    bk = -(2.0 / n_samples) * np.imag(corrected)
    return ak.tolist(), bk.tolist()


def evaluate_error(
    ak_est: List[float], bk_est: List[float], ak_ex: List[float], bk_ex: List[float]
) -> Tuple[float, float]:
    """Menghitung galat absolut maksimum dan RMSE vektor koefisien (a_k, b_k)."""
    diffs = [abs(a - ae) for a, ae in zip(ak_est, ak_ex)] + [abs(b - be) for b, be in zip(bk_est, bk_ex)]
    max_err = max(diffs)
    rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    return max_err, rmse


def benchmark_method(
    runner: Callable[[], Tuple[List[float], List[float]]],
    ak_ex: List[float],
    bk_ex: List[float],
    repeats: int = 3,
) -> Dict[str, float]:
    """Mengukur waktu eksekusi rata-rata (ms) dan akurasi terhadap koefisien eksak."""
    times_ms: List[float] = []
    ak_res: List[float] = []
    bk_res: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        ak_res, bk_res = runner()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    max_err, rmse = evaluate_error(ak_res, bk_res, ak_ex, bk_ex)
    return {
        "max_abs_error": max_err,
        "rmse_coeff": rmse,
        "avg_time_ms": sum(times_ms) / len(times_ms),
    }


def main() -> None:
    """Menjalankan perbandingan akurasi dan kecepatan metode Deret Fourier."""
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
            "grid.alpha": 0.32,
            "grid.linestyle": "--",
        }
    )

    T = 1.0
    A = 1.0
    N = 25
    M_sub = 2000

    signals = [
        (
            "Gigi Gergaji",
            lambda t: fs_lib.sawtooth_wave(t, A, T),
            fs_lib.sawtooth_exact_coefficients(N, A),
        ),
        (
            "Segitiga",
            lambda t: fs_lib.triangle_wave(t, A, T),
            fs_lib.triangle_exact_coefficients(N, A),
        ),
    ]

    method_names = [
        "Manual Simpson 1/3",
        "Manual Trapesium",
        "SciPy quad",
        "NumPy rfft",
    ]

    rows: List[Dict[str, object]] = []
    print("=" * 84)
    print(f"PERBANDINGAN KOEFISIEN DERET FOURIER (N = {N}, M = {M_sub}): MANUAL VS LIBRARY")
    print("=" * 84)
    print(f"{'Sinyal':<14} | {'Metode':<20} | {'Max Error':>12} | {'RMSE Koef':>12} | {'Waktu (ms)':>11}")
    print("-" * 84)

    for sig_name, sig_fn, exact in signals:
        runners = {
            "Manual Simpson 1/3": lambda fn=sig_fn: (
                lambda r: (r["ak"], r["bk"])
            )(fs_lib.compute_fourier_coefficients(fn, T, N, n_subintervals=M_sub, method="simpson")),
            "Manual Trapesium": lambda fn=sig_fn: (
                lambda r: (r["ak"], r["bk"])
            )(fs_lib.compute_fourier_coefficients(fn, T, N, n_subintervals=M_sub, method="trapezoid")),
            "SciPy quad": lambda fn=sig_fn: compute_with_scipy_quad(fn, T, N),
            "NumPy rfft": lambda fn=sig_fn: compute_with_numpy_rfft(fn, T, N, n_samples=2048),
        }
        for m_name in method_names:
            stats = benchmark_method(runners[m_name], exact["ak"], exact["bk"], repeats=3)
            print(
                f"{sig_name:<14} | {m_name:<20} | {stats['max_abs_error']:>12.3e} | "
                f"{stats['rmse_coeff']:>12.3e} | {stats['avg_time_ms']:>11.3f}"
            )
            rows.append(
                {
                    "sinyal": sig_name,
                    "metode": m_name,
                    "max_abs_error": stats["max_abs_error"],
                    "rmse_koefisien": stats["rmse_coeff"],
                    "waktu_rata2_ms": stats["avg_time_ms"],
                }
            )

    # Simpan CSV laporan perbandingan
    csv_path = OUT_DIR / "LAPORAN - (Fourier Series) Perbandingan Manual vs Library.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Visualisasi 1: Perbandingan Akurasi (Max Abs Error, skala log)
    x = np.arange(len(method_names))
    width = 0.36
    err_saw = [max(r["max_abs_error"], 1e-16) for r in rows if r["sinyal"] == "Gigi Gergaji"]
    err_tri = [max(r["max_abs_error"], 1e-16) for r in rows if r["sinyal"] == "Segitiga"]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(x - width / 2, err_saw, width, color="#1f78b4", edgecolor="#222222", label="Gelombang Gigi Gergaji")
    b2 = ax.bar(x + width / 2, err_tri, width, color="#1b9e77", edgecolor="#222222", label="Gelombang Segitiga")
    ax.set_yscale("log")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.45,
                f"{h:.1e}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_title(f"Perbandingan Akurasi Koefisien Deret Fourier ($N={N}$, Skala Log)")
    ax.set_xlabel("Metode Komputasi")
    ax.set_ylabel("Galat Absolut Maksimum vs Eksak")
    ax.set_xticks(x)
    ax.set_xticklabels(method_names)
    ax.set_ylim(1e-17, max(err_saw + err_tri) * 400.0)
    ax.grid(True, axis="y", which="both")
    ax.legend(loc="upper center", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fourier Series) Perbandingan Akurasi Koefisien Metode.png", dpi=200)
    plt.close(fig)

    # Visualisasi 2: Perbandingan Waktu Komputasi (ms, skala log)
    t_saw = [r["waktu_rata2_ms"] for r in rows if r["sinyal"] == "Gigi Gergaji"]
    t_tri = [r["waktu_rata2_ms"] for r in rows if r["sinyal"] == "Segitiga"]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(x - width / 2, t_saw, width, color="#d95f02", edgecolor="#222222", label="Gelombang Gigi Gergaji")
    b2 = ax.bar(x + width / 2, t_tri, width, color="#7570b3", edgecolor="#222222", label="Gelombang Segitiga")
    ax.set_yscale("log")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.25,
                f"{h:.2f} ms",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_title(f"Perbandingan Waktu Komputasi Koefisien Deret Fourier ($N={N}$, Skala Log)")
    ax.set_xlabel("Metode Komputasi")
    ax.set_ylabel("Waktu Eksekusi Rata-Rata (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(method_names)
    ax.set_ylim(min(t_saw + t_tri) * 0.4, max(t_saw + t_tri) * 4.5)
    ax.grid(True, axis="y", which="both")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fourier Series) Perbandingan Waktu Komputasi Metode.png", dpi=200)
    plt.close(fig)

    print("-" * 84)
    print(f"Laporan CSV tersimpan: {csv_path.name}")
    print("=" * 84)


if __name__ == "__main__":
    main()
