"""
Perbandingan Metode Komputasi CFT: Manual (Trapesium & Simpson) vs SciPy quad vs NumPy FFT.

Skrip ini membandingkan empat metode evaluasi numerik Transformasi Fourier Kontinu
terhadap pasangan analitis eksak untuk dua sinyal uji:
  (A) Pulsa Gaussian:       f(t) = exp(-2 * t^2)   <-> sqrt(pi/2) * exp(-pi^2 * xi^2 / 2)
  (B) Eksponensial 2-Sisi:  f(t) = exp(-2 * |t|)   <-> 4 / (4 + (2 * pi * xi)^2)

Keempat metode yang dibandingkan:
1. CFT Manual — Aturan Trapesium Komposit (`lib/`).
2. CFT Manual — Aturan Simpson 1/3 Komposit (`lib/`).
3. Kuadratur Adaptif `scipy.integrate.quad` (integrasi bagian real & imajiner).
4. Pendekatan `numpy.fft.fft` (jumlah Riemann diskrit terskala dt dengan koreksi fase t_0).

RUMUS MATEMATIS:
1. CFT Eksak:
       F(xi) = integral_{-inf}^{+inf} f(t) * exp(-i * 2 * pi * xi * t) dt
2. Aproksimasi CFT berbasis FFT pada N titik seragam t_n = t_0 + n*dt:
       F(xi_k) ~= dt * exp(-i * 2 * pi * xi_k * t_0) * sum_{n=0}^{N-1} f(t_n) * exp(-i * 2 * pi * k * n / N)
       dengan resolusi frekuensi dxi = 1 / (N * dt).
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

cft_lib = importlib.import_module("LIBRARY - (Continuous Fourier Transform) Math Library")


def cft_via_scipy_quad(
    func: Callable[[float], float],
    xi_values: List[float],
    t_min: float,
    t_max: float,
) -> List[complex]:
    """Menghitung CFT memakai scipy.integrate.quad (adaptif Gauss-Kronrod)."""
    out: List[complex] = []
    two_pi = 2.0 * math.pi
    for xi in xi_values:
        re_val, _ = quad(lambda t, x=xi: func(t) * math.cos(two_pi * x * t), t_min, t_max, limit=150)
        im_val, _ = quad(lambda t, x=xi: -func(t) * math.sin(two_pi * x * t), t_min, t_max, limit=150)
        out.append(complex(re_val, im_val))
    return out


def cft_via_numpy_fft(
    func: Callable[[float], float],
    xi_values: List[float],
    t_min: float,
    t_max: float,
    n_samples: int = 2048,
) -> List[complex]:
    """
    Menghitung pendekatan CFT memakai numpy.fft.fft (jumlah Riemann terskala dt
    dengan koreksi pergeseran fase t_min dan interpolasi pada xi_values).
    """
    dt = (t_max - t_min) / n_samples
    t_vals = t_min + np.arange(n_samples) * dt
    samples = np.array([func(float(t)) for t in t_vals], dtype=float)

    fft_raw = np.fft.fftshift(np.fft.fft(samples))
    freqs = np.fft.fftshift(np.fft.fftfreq(n_samples, d=dt))
    phase_shift = np.exp(-2j * np.pi * freqs * t_min)
    cft_fft_grid = dt * phase_shift * fft_raw

    xi_arr = np.array(xi_values, dtype=float)
    re_interp = np.interp(xi_arr, freqs, np.real(cft_fft_grid))
    im_interp = np.interp(xi_arr, freqs, np.imag(cft_fft_grid))
    return [complex(r, i) for r, i in zip(re_interp, im_interp)]


def benchmark(
    runner: Callable[[], List[complex]],
    exact_vals: List[complex],
    repeats: int = 3,
) -> Dict[str, float]:
    """Mengukur waktu eksekusi rata-rata (ms), RMSE, dan galat maksimum."""
    times_ms: List[float] = []
    est: List[complex] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        est = runner()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    err = cft_lib.compute_error_metrics(est, exact_vals)
    return {
        "rmse": err["rmse"],
        "max_abs_error": err["max_abs_error"],
        "avg_time_ms": sum(times_ms) / len(times_ms),
    }


def main() -> None:
    """Menjalankan perbandingan akurasi dan kecepatan metode komputasi CFT."""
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

    xi_vals, _ = cft_lib.uniform_grid(-4.0, 4.0, 80)
    signals: List[Tuple[str, Callable[[float], float], Callable[[float], complex], float, float, int]] = [
        (
            "Pulsa Gaussian",
            lambda t: cft_lib.gaussian_pulse(t, 2.0),
            lambda x: cft_lib.gaussian_cft_exact(x, 2.0),
            -6.0,
            6.0,
            1000,
        ),
        (
            "Eksponensial 2-Sisi",
            lambda t: cft_lib.exp_decay_two_sided(t, 2.0),
            lambda x: cft_lib.exp_decay_two_sided_cft_exact(x, 2.0),
            -10.0,
            10.0,
            2000,
        ),
    ]

    method_names = [
        "Manual Trapesium",
        "Manual Simpson 1/3",
        "SciPy quad",
        "NumPy FFT",
    ]

    rows: List[Dict[str, object]] = []
    print("=" * 90)
    print("PERBANDINGAN METODE KOMPUTASI CFT: MANUAL VS SCIPY QUAD VS NUMPY FFT")
    print("=" * 90)
    print(f"{'Sinyal':<20} | {'Metode':<19} | {'RMSE vs Eksak':>14} | {'Max Error':>12} | {'Waktu (ms)':>11}")
    print("-" * 90)

    for sig_name, fn, exact_fn, t_min, t_max, m_sub in signals:
        exact_vals = [exact_fn(xi) for xi in xi_vals]
        runners = {
            "Manual Trapesium": lambda f=fn, a=t_min, b=t_max, m=m_sub: cft_lib.cft_numerical(
                f, xi_vals, t_min=a, t_max=b, n_subintervals=m, method="trapezoid"
            ),
            "Manual Simpson 1/3": lambda f=fn, a=t_min, b=t_max, m=m_sub: cft_lib.cft_numerical(
                f, xi_vals, t_min=a, t_max=b, n_subintervals=m, method="simpson"
            ),
            "SciPy quad": lambda f=fn, a=t_min, b=t_max: cft_via_scipy_quad(f, xi_vals, a, b),
            "NumPy FFT": lambda f=fn, a=t_min, b=t_max: cft_via_numpy_fft(f, xi_vals, a, b, n_samples=4096),
        }
        for m_name in method_names:
            stats = benchmark(runners[m_name], exact_vals, repeats=3)
            print(
                f"{sig_name:<20} | {m_name:<19} | {stats['rmse']:>14.3e} | "
                f"{stats['max_abs_error']:>12.3e} | {stats['avg_time_ms']:>11.3f}"
            )
            rows.append(
                {
                    "sinyal": sig_name,
                    "metode": m_name,
                    "rmse_vs_eksak": stats["rmse"],
                    "max_abs_error": stats["max_abs_error"],
                    "waktu_rata2_ms": stats["avg_time_ms"],
                }
            )

    csv_path = OUT_DIR / "LAPORAN - (Continuous Fourier Transform) Perbandingan Manual vs Library.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    x = np.arange(len(method_names))
    width = 0.36
    rmse_g = [max(r["rmse_vs_eksak"], 1e-16) for r in rows if r["sinyal"] == "Pulsa Gaussian"]
    rmse_e = [max(r["rmse_vs_eksak"], 1e-16) for r in rows if r["sinyal"] == "Eksponensial 2-Sisi"]

    # Grafik 1: Perbandingan Akurasi RMSE (skala log)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(x - width / 2, rmse_g, width, color="#1f78b4", edgecolor="#222222", label="Pulsa Gaussian ($e^{-2t^2}$)")
    b2 = ax.bar(x + width / 2, rmse_e, width, color="#1b9e77", edgecolor="#222222", label="Eksponensial 2-Sisi ($e^{-2|t|}$)")
    ax.set_yscale("log")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h * 1.6, f"{h:.1e}", ha="center", va="bottom", fontsize=8.4)

    ax.set_title("Perbandingan Akurasi Metode Komputasi CFT (RMSE vs Analitik Eksak)")
    ax.set_xlabel("Metode Komputasi")
    ax.set_ylabel("RMSE terhadap Spektrum Eksak (skala log)")
    ax.set_xticks(x)
    ax.set_xticklabels(method_names)
    ax.set_ylim(1e-17, max(rmse_g + rmse_e) * 400.0)
    ax.grid(True, axis="y", which="both")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Perbandingan Akurasi Metode CFT.png", dpi=200)
    plt.close(fig)

    # Grafik 2: Perbandingan Waktu Komputasi (ms, skala log)
    time_g = [r["waktu_rata2_ms"] for r in rows if r["sinyal"] == "Pulsa Gaussian"]
    time_e = [r["waktu_rata2_ms"] for r in rows if r["sinyal"] == "Eksponensial 2-Sisi"]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(x - width / 2, time_g, width, color="#d95f02", edgecolor="#222222", label="Pulsa Gaussian ($M=1000$)")
    b2 = ax.bar(x + width / 2, time_e, width, color="#7570b3", edgecolor="#222222", label="Eksponensial 2-Sisi ($M=2000$)")
    ax.set_yscale("log")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h * 1.25, f"{h:.2f} ms", ha="center", va="bottom", fontsize=8.4)

    ax.set_title("Perbandingan Waktu Komputasi Metode CFT (81 Titik Frekuensi, Skala Log)")
    ax.set_xlabel("Metode Komputasi")
    ax.set_ylabel("Waktu Eksekusi Rata-Rata (ms, skala log)")
    ax.set_xticks(x)
    ax.set_xticklabels(method_names)
    ax.set_ylim(min(time_g + time_e) * 0.4, max(time_g + time_e) * 5.0)
    ax.grid(True, axis="y", which="both")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Perbandingan Waktu Komputasi Metode CFT.png", dpi=200)
    plt.close(fig)

    print("-" * 90)
    print(f"Laporan CSV tersimpan: {csv_path.name}")
    print("=" * 90)


if __name__ == "__main__":
    main()
