"""
Eksperimen Matematis Mandiri: Orde Konvergensi, Sudut Optimal Balistik, dan Efisiensi RK4.

Skrip ini menjalankan tiga skenario eksperimen matematis independen menggunakan
library matematis mandiri Metode Runge-Kutta:
1. Skenario 1: Pembuktian orde konvergensi empiris Euler (p ~= 1), RK2 (p ~= 2),
   RK3 (p ~= 3), dan RK4 (p ~= 4) pada dua PDB uji berbeda:
   - PDB A (peluruhan eksponensial): y' = -1.5 * y, y(0) = 1
   - PDB B (osilasi terpaksa linear): y' = cos(3x) - 0.5 * y, y(0) = 0
2. Skenario 2: Analisis sudut peluncuran optimal pada rentang theta in [10, 80] deg,
   membuktikan bahwa sudut optimal ruang hampa theta* = 45 deg bergeser turun menjadi
   theta* < 45 deg akibat gaya hambatan udara kuadratik non-linear.
3. Skenario 3: Evaluasi efisiensi komputasi (akurasi galat jarak horizontal terhadap
   jumlah evaluasi fungsi nfev) antara Euler, RK2, RK3, dan RK4 pada lintasan balistik
   berhambatan udara.

RUMUS MATEMATIS:
- Solusi eksak PDB A: y(x) = exp(-1.5 * x)
- Solusi eksak PDB B: y(x) = (2/37)*cos(3x) + (12/37)*sin(3x) - (2/37)*exp(-0.5*x)
- Orde konvergensi empiris:
      E(h) ~= C * h^p   =>   p = ln(E(h_1) / E(h_2)) / ln(h_1 / h_2)
- Efisiensi komputasi (Work-Precision):
      Biaya komputasi diukur oleh jumlah evaluasi fungsi turunan (nfev),
      sedangkan akurasi diukur oleh |R_numerik - R_referensi|.
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

rk = importlib.import_module("LIBRARY - (Runge-Kutta Method) Math Library")


def _plot_convergence_study(
    title: str,
    f,
    y_exact_end: float,
    x0: float,
    y0: float,
    x_end: float,
    hs: List[float],
    out_filename: str,
) -> Path:
    """Menjalankan dan memvisualisasikan uji orde konvergensi Euler, RK2, RK3, RK4."""
    methods = [
        ("euler", "Euler (Orde 1)", "#C0392B", "o"),
        ("rk2", "RK2 Heun (Orde 2)", "#D35400", "s"),
        ("rk3", "RK3 Klasik (Orde 3)", "#8E44AD", "^"),
        ("rk4", "RK4 Klasik (Orde 4)", "#1F618D", "D"),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    print(f"\n--- {title} ---")
    print(f"{'Metode':<20} | {'Slope log-log p':>16} | {'Galat (h terkecil)':>20}")
    print("-" * 64)

    for key, label, color, marker in methods:
        errs = []
        for h in hs:
            _, ys = rk.solve_ode_scalar(f, x0, y0, x_end, h, method=key)
            errs.append(abs(ys[-1] - y_exact_end))
        est = rk.estimate_convergence_order(hs, errs)
        p_slope = est["loglog_slope"]
        print(f"{label:<20} | {p_slope:16.4f} | {errs[-1]:20.6e}")

        ax.loglog(
            hs,
            errs,
            marker=marker,
            linewidth=2.0,
            markersize=6.8,
            color=color,
            label=f"{label} (p = {p_slope:.2f})",
        )

    ax.set_title(title, fontsize=11.6, fontweight="bold", pad=10)
    ax.set_xlabel("Ukuran Langkah h (skala log)", fontsize=10.5)
    ax.set_ylabel("Galat Global |y_eksak - y_numerik| (skala log)", fontsize=10.5)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True, fontsize=9.2)
    fig.tight_layout()
    out_path = VIS_DIR / out_filename
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def skenario_1_orde_konvergensi() -> tuple[Path, Path]:
    """Membuktikan orde konvergensi p ~= 1, 2, 3, 4 pada dua PDB uji berbeda."""
    print("=" * 78)
    print("SKENARIO 1: PEMBUKTIAN ORDE KONVERGENSI EULER, RK2, RK3, DAN RK4")
    print("=" * 78)

    # PDB A: y' = -1.5y, y(0) = 1, x in [0, 2]
    hs_a = [0.2, 0.1, 0.05, 0.025, 0.0125]
    p_a = _plot_convergence_study(
        title="Orde Konvergensi Empiris pada PDB y' = -1.5y (x in [0, 2])",
        f=lambda x, y: -1.5 * y,
        y_exact_end=math.exp(-3.0),
        x0=0.0,
        y0=1.0,
        x_end=2.0,
        hs=hs_a,
        out_filename="VISUALISASI - (Runge-Kutta Method) Orde Konvergensi PDB Eksponensial.png",
    )

    # PDB B: y' = cos(3x) - 0.5y, y(0) = 0, x in [0, 4]
    # Solusi eksak: y(x) = (2/37)*cos(3x) + (12/37)*sin(3x) - (2/37)*exp(-0.5x)
    hs_b = [0.2, 0.1, 0.05, 0.025, 0.0125]
    exact_b = (
        (2.0 / 37.0) * math.cos(12.0)
        + (12.0 / 37.0) * math.sin(12.0)
        - (2.0 / 37.0) * math.exp(-2.0)
    )
    p_b = _plot_convergence_study(
        title="Orde Konvergensi Empiris pada PDB y' = cos(3x) - 0.5y (x in [0, 4])",
        f=lambda x, y: math.cos(3.0 * x) - 0.5 * y,
        y_exact_end=exact_b,
        x0=0.0,
        y0=0.0,
        x_end=4.0,
        hs=hs_b,
        out_filename="VISUALISASI - (Runge-Kutta Method) Orde Konvergensi PDB Osilasi Terpaksa.png",
    )
    return p_a, p_b


def skenario_2_sudut_optimal_balistik() -> Path:
    """Membuktikan pergeseran sudut peluncuran optimal dari 45 deg ke < 45 deg akibat drag."""
    print("\n" + "=" * 78)
    print("SKENARIO 2: ANALISIS PERGESERAN SUDUT PELUNCURAN OPTIMAL AKIBAT HAMBATAN UDARA")
    print("=" * 78)

    v0 = 40.0
    g = 9.8
    angles = np.linspace(10.0, 80.0, 71)
    drag_cases = [
        (0.0, "Vakum (0.000)", "#1B365D", "-"),
        (0.005, "c_d/m = 0.005", "#27AE60", "--"),
        (0.015, "c_d/m = 0.015", "#D35400", "-."),
        (0.030, "c_d/m = 0.030", "#C0392B", ":"),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    print(f"{'c_d/m (1/m)':>12} | {'Sudut Optimal theta*':>22} | {'Jarak Maksimum R* (m)':>22}")
    print("-" * 64)

    for drag, label, color, ls in drag_cases:
        ranges = [
            rk.simulate_projectile(v0, float(th), h=0.02, g=g, drag_over_m=drag, method="rk4")[
                "range_m"
            ]
            for th in angles
        ]
        best_idx = int(np.argmax(ranges))
        best_angle = float(angles[best_idx])
        best_range = float(ranges[best_idx])
        print(f"{drag:12.4f} | {best_angle:20.1f}° | {best_range:22.4f}")

        ax.plot(
            angles,
            ranges,
            linestyle=ls,
            linewidth=2.1,
            color=color,
            label=f"{label}  (theta*={best_angle:.0f} deg, R*={best_range:.1f} m)",
        )
        ax.scatter([best_angle], [best_range], color=color, s=55, zorder=5)

    ax.axvline(45.0, color="#7F8C8D", linestyle="--", linewidth=1.1, alpha=0.75)
    ax.set_title(
        "Pergeseran Sudut Optimal (theta*) akibat Hambatan Udara Kuadratik (v0 = 40 m/s)",
        fontsize=11.2,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Sudut Peluncuran theta (derajat)", fontsize=10.5)
    ax.set_ylabel("Jarak Horizontal R (m)", fontsize=10.5)
    ax.set_ylim(0.0, 205.0)
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(loc="upper center", frameon=True, fontsize=8.5, ncol=2)
    fig.tight_layout()
    out_path = (
        VIS_DIR
        / "VISUALISASI - (Runge-Kutta Method) Pergeseran Sudut Optimal akibat Hambatan Udara.png"
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def skenario_3_efisiensi_komputasi() -> Path:
    """Membandingkan efisiensi komputasi (galat vs nfev) Euler, RK2, RK3, RK4 pada balistik drag."""
    print("\n" + "=" * 78)
    print("SKENARIO 3: EFISIENSI KOMPUTASI (AKURASI vs nfev) PADA LINTASAN BERHAMBATAN UDARA")
    print("=" * 78)

    v0, angle, g, drag = 40.0, 45.0, 9.8, 0.015
    # Solusi referensi ultra-presisi dengan RK4 langkah h = 0.0002 s
    ref = rk.simulate_projectile(v0, angle, h=0.0002, g=g, drag_over_m=drag, method="rk4")
    r_ref = ref["range_m"]
    print(f"Referensi presisi tinggi (RK4, h=0.0002 s): R_ref = {r_ref:.10f} m")

    method_specs: List[Dict[str, object]] = [
        {"key": "euler", "label": "Euler (Orde 1)", "color": "#C0392B", "marker": "o", "hs": [0.2, 0.1, 0.05, 0.02, 0.01, 0.005]},
        {"key": "rk2", "label": "RK2 Heun (Orde 2)", "color": "#D35400", "marker": "s", "hs": [0.4, 0.2, 0.1, 0.05, 0.02, 0.01]},
        {"key": "rk3", "label": "RK3 Klasik (Orde 3)", "color": "#8E44AD", "marker": "^", "hs": [0.6, 0.4, 0.2, 0.1, 0.05, 0.025]},
        {"key": "rk4", "label": "RK4 Klasik (Orde 4)", "color": "#1F618D", "marker": "D", "hs": [0.8, 0.5, 0.25, 0.1, 0.05, 0.025]},
    ]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    print(f"{'Metode':<20} | {'h':>8} | {'nfev':>7} | {'|R - R_ref| (m)':>16}")
    print("-" * 62)

    for spec in method_specs:
        nfevs = []
        errs = []
        for h in spec["hs"]:
            sim = rk.simulate_projectile(v0, angle, h=h, g=g, drag_over_m=drag, method=spec["key"])
            err = max(abs(sim["range_m"] - r_ref), 1e-14)
            nfevs.append(sim["nfev"])
            errs.append(err)
            if h in (spec["hs"][0], spec["hs"][-1]):
                print(f"{spec['label']:<20} | {h:8.4f} | {sim['nfev']:7d} | {err:16.4e}")

        ax.loglog(
            nfevs,
            errs,
            marker=spec["marker"],
            linewidth=2.1,
            markersize=6.8,
            color=spec["color"],
            label=spec["label"],
        )

    ax.set_title(
        "Diagram Work-Precision: Efisiensi Komputasi Euler, RK2, RK3, dan RK4 (c_d/m = 0.015)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Jumlah Evaluasi Fungsi nfev (skala log)", fontsize=10.5)
    ax.set_ylabel("Galat Jarak Horizontal |R - R_ref| (m, skala log)", fontsize=10.5)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", frameon=True, fontsize=9.5)
    fig.tight_layout()
    out_path = (
        VIS_DIR
        / "VISUALISASI - (Runge-Kutta Method) Efisiensi Komputasi Euler RK2 RK3 RK4.png"
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    """Menjalankan seluruh skenario eksperimen matematis Runge-Kutta."""
    p1, p2 = skenario_1_orde_konvergensi()
    p3 = skenario_2_sudut_optimal_balistik()
    p4 = skenario_3_efisiensi_komputasi()

    print("\nSeluruh visualisasi eksperimen tersimpan:")
    for p in [p1, p2, p3, p4]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
