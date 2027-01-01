"""Perbandingan Implementasi: Newton-Raphson Mandiri vs Library SciPy.

Membandingkan keakuratan akar suku bunga bulanan, bunga efektif tahunan,
jumlah iterasi, dan waktu komputasi antara implementasi Newton-Raphson mandiri
(`lib/`) melawan `scipy.optimize.newton` dan `scipy.optimize.brentq`.

RUMUS MATEMATIS:
- Persamaan Anuitas Kredit:
    f(j)  = 1 - (1 + j)^(-n) - (PV / C) * j = 0
    f'(j) = n * (1 + j)^(-n - 1) - (PV / C)
- Pembaruan Newton-Raphson:
    j_{k+1} = j_k - f(j_k) / f'(j_k)
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

nr = importlib.import_module("LIBRARY - (Newton-Raphson Method) Math Library")


def run_comparison() -> pd.DataFrame:
    """Menjalankan benchmark perbandingan manual vs SciPy pada tiga tenor kredit."""
    pv = 17_930_000.0
    cases = [
        (12, 2_007_000.0, 0.049895),
        (24, 1_411_000.0, 0.056630),
        (36, 930_000.0, 0.036990),
    ]

    rows: List[Dict[str, object]] = []
    print("=== PERBANDINGAN NEWTON-RAPHSON MANDIRI VS SCIPY ===")
    print(f"{'Tenor':>6} | {'Metode':<18} | {'j_bulanan':>12} | {'i_tahunan':>10} | {'Iter':>5} | {'Waktu(ms)':>10}")
    print("-" * 74)

    for tenor, pay, j0 in cases:
        f = lambda j, p=pay, n=tenor: nr.annuity_function(j, pv, p, n)
        df = lambda j, p=pay, n=tenor: nr.annuity_derivative(j, pv, p, n)

        # 1. Newton-Raphson Mandiri
        t0 = time.perf_counter()
        j_man, hist_man = nr.newton_raphson_root(f, df, j0, tol=1e-10, max_iter=100)
        dt_man = (time.perf_counter() - t0) * 1000.0

        # 2. SciPy optimize.newton
        t0 = time.perf_counter()
        j_sp, res_sp = optimize.newton(f, x0=j0, fprime=df, tol=1e-10, full_output=True)
        dt_sp = (time.perf_counter() - t0) * 1000.0

        # 3. SciPy optimize.brentq (metode bracketing hybrid)
        t0 = time.perf_counter()
        j_br, res_br = optimize.brentq(f, 0.005, 0.15, xtol=1e-10, full_output=True)
        dt_br = (time.perf_counter() - t0) * 1000.0

        for name, j_val, iters, dt_ms in [
            ("NR Mandiri (lib)", j_man, len(hist_man), dt_man),
            ("SciPy newton", float(j_sp), int(res_sp.iterations), dt_sp),
            ("SciPy brentq", float(j_br), int(res_br.iterations), dt_br),
        ]:
            i_yr = nr.effective_annual_rate(j_val, 12)
            diff_vs_brentq = abs(j_val - float(j_br))
            rows.append(
                {
                    "Tenor_Bulan": tenor,
                    "Metode": name,
                    "Bunga_Bulanan": j_val,
                    "Bunga_Tahunan_Persen": i_yr * 100.0,
                    "Iterasi": iters,
                    "Waktu_ms": dt_ms,
                    "Selisih_vs_Brentq": diff_vs_brentq,
                }
            )
            print(f"{tenor:>6d} | {name:<18} | {j_val:12.8f} | {i_yr*100:9.4f}% | {iters:>5d} | {dt_ms:10.4f}")

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(OUT_DIR / "LAPORAN - (Newton-Raphson Method) Perbandingan Manual vs SciPy.csv", index=False)

    # Plot 1: Perbandingan jumlah iterasi per tenor
    tenors = [12, 24, 36]
    methods = ["NR Mandiri (lib)", "SciPy newton", "SciPy brentq"]
    colors = ["#1f77b4", "#2ca02c", "#dd6b20"]
    x = np.arange(len(tenors))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for idx, (m, col) in enumerate(zip(methods, colors)):
        iters = [int(comp_df[(comp_df["Tenor_Bulan"] == t) & (comp_df["Metode"] == m)]["Iterasi"].iloc[0]) for t in tenors]
        bars = ax.bar(x + (idx - 1) * w, iters, w, color=col, label=m)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.15, str(int(h)), ha="center", va="bottom", fontsize=9.5)
    ax.set_title("Perbandingan Jumlah Iterasi: Newton-Raphson Mandiri vs SciPy", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Tenor {t} Bulan" for t in tenors])
    ax.set_ylabel("Jumlah Iterasi Hingga Konvergen (tol=1e-10)")
    ax.set_ylim(0, max(comp_df["Iterasi"]) + 2.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Newton-Raphson Method) Perbandingan Iterasi Manual vs SciPy.png", dpi=200)
    plt.close(fig)

    # Plot 2: Perbandingan selisih akar terhadap solusi brentq
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for m, col, marker in [("NR Mandiri (lib)", "#1f77b4", "o"), ("SciPy newton", "#2ca02c", "s")]:
        diffs = [
            max(float(comp_df[(comp_df["Tenor_Bulan"] == t) & (comp_df["Metode"] == m)]["Selisih_vs_Brentq"].iloc[0]), 1e-16)
            for t in tenors
        ]
        ax.semilogy(tenors, diffs, marker=marker, linewidth=2.2, color=col, label=m)
    ax.set_title("Selisih Estimasi Suku Bunga terhadap Referensi Brentq", fontweight="bold")
    ax.set_xticks(tenors)
    ax.set_xticklabels([f"{t} Bulan" for t in tenors])
    ax.set_ylabel("Selisih Absolut |j - j_brentq| (Skala Log)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Newton-Raphson Method) Perbandingan Akurasi Manual vs SciPy.png", dpi=200)
    plt.close(fig)

    return comp_df


def main() -> None:
    """Titik masuk utama perbandingan manual vs SciPy."""
    run_comparison()
    print(f"\nLaporan & grafik perbandingan tersimpan di: {OUT_DIR} dan {VIS_DIR}")


if __name__ == "__main__":
    main()
