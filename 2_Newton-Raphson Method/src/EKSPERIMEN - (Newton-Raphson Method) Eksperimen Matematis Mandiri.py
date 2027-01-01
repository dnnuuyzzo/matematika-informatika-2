"""Eksperimen Matematis Mandiri: Karakteristik Konvergensi Metode Newton-Raphson.

Membuktikan konsep matematis utama Metode Newton-Raphson melalui dua skenario:
1. Perbandingan kecepatan dan orde konvergensi metode Bisection (linear, p=1),
   Secant (superlinear, p≈1.618), dan Newton-Raphson (kuadratik, p=2) pada
   persamaan anuitas kredit tenor 24 bulan dan fungsi polinomial uji.
2. Analisis sensitivitas pemilihan tebakan awal j_0 pada persamaan anuitas
   (menunjukkan daerah konvergen aman serta risiko divergen apabila tebakan
   awal berada dekat titik stasioner f'(j) = 0).

RUMUS MATEMATIS:
- Orde Konvergensi Empiris p:
    |e_{k+1}| ≈ C * |e_k|^p   ==>   log(|e_{k+1}|) ≈ p * log(|e_k|) + log(C)
- Metode Newton-Raphson:
    x_{k+1} = x_k - f(x_k) / f'(x_k)
- Titik Stasioner Kritis Persamaan Anuitas:
    f'(j_kritis) = n * (1 + j_kritis)^(-n - 1) - (PV / C) = 0
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

nr = importlib.import_module("LIBRARY - (Newton-Raphson Method) Math Library")


def experiment_convergence_methods() -> List[Dict[str, object]]:
    """Skenario 1: Membuktikan keunggulan konvergensi kuadratik Newton-Raphson."""
    pv, pay, n = 17_930_000.0, 1_411_000.0, 24
    f = lambda j: nr.annuity_function(j, pv, pay, n)
    df = lambda j: nr.annuity_derivative(j, pv, pay, n)

    # Akar referensi presisi tinggi
    j_exact, _ = nr.newton_raphson_root(f, df, 0.05663, tol=1e-14, max_iter=50)

    _, hist_nr = nr.newton_raphson_root(f, df, 0.03, tol=1e-12, max_iter=50)
    _, hist_sec = nr.secant_method(f, 0.02, 0.03, tol=1e-12, max_iter=80)
    _, hist_bis = nr.bisection_method(f, 0.01, 0.12, tol=1e-12, max_iter=100)

    err_nr = [max(abs(r["x_k"] - j_exact), 1e-15) for r in hist_nr]
    err_sec = [max(abs(r["x_k"] - j_exact), 1e-15) for r in hist_sec]
    err_bis = [max(abs(r["x_k"] - j_exact), 1e-15) for r in hist_bis]

    ord_nr = nr.estimate_convergence_order(err_nr)
    ord_sec = nr.estimate_convergence_order(err_sec)
    ord_bis = nr.estimate_convergence_order(err_bis)

    print("=== EKSPERIMEN 1: KONVERGENSI BISECTION vs SECANT vs NEWTON-RAPHSON ===")
    print(f"  Bisection      : {len(hist_bis):2d} iterasi | orde empiris p ≈ {ord_bis:.2f}")
    print(f"  Secant         : {len(hist_sec):2d} iterasi | orde empiris p ≈ {ord_sec:.2f}")
    print(f"  Newton-Raphson : {len(hist_nr):2d} iterasi | orde empiris p ≈ {ord_nr:.2f}")

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.semilogy(range(1, len(err_bis) + 1), err_bis, "s--", color="#718096", linewidth=1.8, markersize=4, label=f"Bisection ({len(err_bis)} iter, linear)")
    ax.semilogy(range(1, len(err_sec) + 1), err_sec, "^-.", color="#dd6b20", linewidth=2.0, markersize=5, label=f"Secant ({len(err_sec)} iter, p≈{ord_sec:.2f})")
    ax.semilogy(range(1, len(err_nr) + 1), err_nr, "o-", color="#1f77b4", linewidth=2.4, markersize=6, label=f"Newton-Raphson ({len(err_nr)} iter, p≈{ord_nr:.2f})")
    ax.set_title("Perbandingan Laju Konvergensi Galat |j_k - j*| pada Persamaan Anuitas", fontweight="bold")
    ax.set_xlabel("Iterasi ke-k")
    ax.set_ylabel("Galat Absolut |j_k - j*| (Skala Log)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Newton-Raphson Method) Eksperimen Perbandingan Konvergensi.png", dpi=200)
    plt.close(fig)

    return [
        {"Metode": "Bisection", "Iterasi": len(hist_bis), "Orde_Empiris": ord_bis, "Galat_Akhir": err_bis[-1]},
        {"Metode": "Secant", "Iterasi": len(hist_sec), "Orde_Empiris": ord_sec, "Galat_Akhir": err_sec[-1]},
        {"Metode": "Newton-Raphson", "Iterasi": len(hist_nr), "Orde_Empiris": ord_nr, "Galat_Akhir": err_nr[-1]},
    ]


def experiment_initial_guess_sensitivity() -> List[Dict[str, object]]:
    """Skenario 2: Mengamati pengaruh tebakan awal j_0 terhadap konvergensi dan titik akar."""
    pv, pay, n = 17_930_000.0, 1_411_000.0, 24
    f = lambda j: nr.annuity_function(j, pv, pay, n)
    df = lambda j: nr.annuity_derivative(j, pv, pay, n)

    # Titik stasioner f'(j) = 0 -> (1+j)^(n+1) = n * C / PV
    ratio = pv / pay
    j_stat = (n / ratio) ** (1.0 / (n + 1)) - 1.0

    guesses = [0.005, 0.030, 0.05663, 0.100, 0.200]
    rows: List[Dict[str, object]] = []

    print(f"\n=== EKSPERIMEN 2: SENSITIVITAS TEBAKAN AWAL (Titik Stasioner j_kritis = {j_stat:.5f}) ===")
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for g in guesses:
        try:
            root, hist = nr.newton_raphson_root(f, df, g, tol=1e-10, max_iter=30)
            traj = [r["x_k"] * 100.0 for r in hist] + [root * 100.0]
            status = "Akar Positif" if root > 0.01 else "Akar Trivial (j=0)"
            print(f"  j0 = {g:6.4f} -> akar = {root:+.6f} ({status}) dalam {len(hist)} iterasi")
            ax.plot(range(len(traj)), traj, marker="o", linewidth=2.0, label=f"j0 = {g*100:.2f}% ({status})")
            rows.append({"Tebakan_j0": g, "Akar": root, "Iterasi": len(hist), "Status": status})
        except Exception as exc:
            print(f"  j0 = {g:6.4f} -> Gagal ({exc})")
            rows.append({"Tebakan_j0": g, "Akar": float("nan"), "Iterasi": -1, "Status": str(exc)})

    ax.axhline(j_stat * 100.0, color="black", linestyle=":", linewidth=1.4, label=f"Titik Stasioner j_kritis ({j_stat*100:.2f}%)")
    ax.set_title("Pengaruh Tebakan Awal j_0 terhadap Lintasan Akar Newton-Raphson", fontweight="bold")
    ax.set_xlabel("Langkah Iterasi ke-k")
    ax.set_ylabel("Nilai Tebakan Bunga Bulanan j (%)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Newton-Raphson Method) Eksperimen Sensitivitas Tebakan Awal.png", dpi=200)
    plt.close(fig)
    return rows


def main() -> None:
    """Menjalankan seluruh eksperimen matematis mandiri Newton-Raphson."""
    r1 = experiment_convergence_methods()
    r2 = experiment_initial_guess_sensitivity()
    pd.DataFrame(r1).to_csv(OUT_DIR / "LAPORAN - (Newton-Raphson Method) Eksperimen Konvergensi.csv", index=False)
    pd.DataFrame(r2).to_csv(OUT_DIR / "LAPORAN - (Newton-Raphson Method) Eksperimen Tebakan Awal.csv", index=False)
    print(f"\nLaporan & grafik eksperimen tersimpan di: {OUT_DIR} dan {VIS_DIR}")


if __name__ == "__main__":
    main()
