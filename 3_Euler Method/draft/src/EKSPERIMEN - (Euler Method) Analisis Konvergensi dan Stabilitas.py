"""
Eksperimen Matematis Mandiri: Analisis Konvergensi, Stabilitas, dan PDB Non-Linear Metode Euler.

Skrip ini menguji tiga skenario matematis fundamental untuk memverifikasi teori
Metode Euler Eksplisit dan Implisit menggunakan pustaka mandiri di folder lib/:

SKENARIO 1 — Uji Orde Konvergensi Global O(h):
    PDB   : dy/dx = -y + sin(x),   y(0) = 1,   x in [0, 2]
    Eksak : y(x) = 0.5 * (sin(x) - cos(x) + 3 * exp(-x))
    Uji pada 6 ukuran langkah h in {0.4, 0.2, 0.1, 0.05, 0.025, 0.0125} membuktikan
    orde empiris p ≈ 1.0 untuk Explicit & Backward Euler melalui regresi log-log.

SKENARIO 2 — Analisis Batas Stabilitas Linear |1 + h * lambda| <= 1 pada PDB Stiff:
    PDB   : dy/dx = -15 * y,   y(0) = 1   ==>  lambda = -15
    Batas stabilitas Explicit Euler: h_kritis = 2 / |lambda| = 2 / 15 ≈ 0.1333.
    Variasi h in {0.05, 0.10, 0.13, 0.15} membuktikan transisi:
        - h = 0.05 : 1 + h*lambda = +0.25 (stabil monoton)
        - h = 0.10 : 1 + h*lambda = -0.50 (osilasi teredam)
        - h = 0.13 : 1 + h*lambda = -0.95 (nyaris batas, osilasi pelan mereda)
        - h = 0.15 : 1 + h*lambda = -1.25 (TIDAK STABIL / DIVERGEN untuk Explicit,
                                           tetapi STABIL untuk Backward Euler!)

SKENARIO 3 — Model Pertumbuhan Logistik Non-Linear (Verhulst):
    PDB   : dy/dt = r * y * (1 - y / K),   r = 1.2, K = 100, y(0) = 5, t in [0, 8]
    Eksak : y(t) = K / (1 + ((K - y0) / y0) * exp(-r * t))
    Membuktikan kinerja Explicit Euler vs Backward Euler (Newton-Raphson) pada PDB non-linear.
"""

import importlib
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

euler = importlib.import_module("LIBRARY - (Euler Method) Math Library")
plt.style.use("seaborn-v0_8-whitegrid")


def eksperimen_konvergensi() -> None:
    """
    Skenario 1: Memverifikasi orde konvergensi global p ≈ 1 pada dy/dx = -y + sin(x)
    dengan 6 variasi ukuran langkah h menggunakan plot log-log terpisah.
    """
    print("=" * 78)
    print("SKENARIO 1: UJI ORDE KONVERGENSI O(h) PADA dy/dx = -y + sin(x), y(0) = 1")
    print("=" * 78)
    f = lambda x, y: -y + math.sin(x)
    exact = lambda x: 0.5 * (math.sin(x) - math.cos(x) + 3.0 * math.exp(-x))
    hs = [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    method_specs = [
        ("explicit", "Explicit Euler", "o", "#d62728"),
        ("backward", "Backward Euler", "^", "#2ca02c"),
        ("modified", "Modified Euler (Pembanding)", "s", "#1f77b4"),
    ]

    for method, label, marker, color in method_specs:
        rmses = []
        for h in hs:
            xs, ys = euler.solve_ode_euler(f, 0.0, 1.0, 2.0, h, method=method)
            rmses.append(euler.compute_error_metrics([exact(x) for x in xs], ys)["rmse"])
        order = euler.estimate_convergence_order(hs, rmses)
        print(f"  {label:<28} | RMSE(h=0.4)={rmses[0]:.5f} -> RMSE(h=0.0125)={rmses[-1]:.6f} | p ≈ {order:.3f}")
        ax.loglog(hs, rmses, marker=marker, color=color, linewidth=2.1, markersize=6, label=f"{label} (p ≈ {order:.2f})")

    # Garis referensi teoretis kemiringan O(h)
    ref_o1 = [0.22 * h for h in hs]
    ax.loglog(hs, ref_o1, "--", color="#555555", linewidth=1.4, label="Garis Referensi O(h)")

    ax.set_title("Skenario 1: Konvergensi RMSE terhadap Ukuran Langkah h (Skala Log-Log)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Ukuran Langkah h (skala log)", fontsize=11)
    ax.set_ylabel("Root Mean Squared Error (skala log)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.4)
    ax.grid(True, which="both", linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Analisis Konvergensi Ukuran Langkah.png", dpi=200)
    plt.close(fig)


def eksperimen_stabilitas_stiff() -> None:
    """
    Skenario 2: Analisis batas stabilitas |1 + h*lambda| <= 1 pada dy/dx = -15y
    (h_kritis = 2/15 ≈ 0.1333) dengan variasi h in {0.05, 0.10, 0.13, 0.15}.
    Menyimpan dua grafik terpisah: variasi h Explicit & duel Explicit vs Backward di h=0.15.
    """
    print("\n" + "=" * 78)
    print("SKENARIO 2: ANALISIS BATAS STABILITAS dy/dx = -15*y (h_kritis = 2/15 = 0.1333)")
    print("=" * 78)
    lam = -15.0
    f = lambda x, y: lam * y
    exact = lambda x: math.exp(lam * x)
    hs_test = [0.05, 0.10, 0.13, 0.15]

    print(f"{'h':>6} | {'1 + h*lam':>10} | {'|R_exp|':>8} | {'Exp y(1.5)':>12} | {'Bck y(1.5)':>12} | Status Explicit")
    print("-" * 78)

    explicit_runs = []
    for h in hs_test:
        r_exp = euler.euler_amplification_factor(h, lam, "explicit").real
        xs_e, ys_e = euler.solve_ode_euler(f, 0.0, 1.0, 1.5, h, method="explicit")
        xs_b, ys_b = euler.solve_ode_euler(f, 0.0, 1.0, 1.5, h, method="backward")
        if abs(r_exp) > 1.0:
            status = "TIDAK STABIL (DIVERGEN)"
        elif r_exp < 0.0:
            status = "STABIL (OSILASI TEREDAM)"
        else:
            status = "STABIL MONOTON"
        print(f"{h:6.2f} | {r_exp:+10.3f} | {abs(r_exp):8.3f} | {ys_e[-1]:+12.5f} | {ys_b[-1]:12.6f} | {status}")
        explicit_runs.append((h, r_exp, xs_e, ys_e))

    # Visualisasi 2A (Terpisah): Pengaruh variasi h pada Explicit Euler di sekitar h_kritis
    x_fine = np.linspace(0.0, 1.5, 300)
    styles = [
        ("#1f77b4", "-o", "h = 0.05 (1+h*lam = +0.25, Monoton)"),
        ("#2ca02c", "-s", "h = 0.10 (1+h*lam = -0.50, Osilasi Teredam)"),
        ("#ff7f0e", "--^", "h = 0.13 (1+h*lam = -0.95, Nyaris Batas)"),
        ("#d62728", ":d", "h = 0.15 (1+h*lam = -1.25, Divergen!)"),
    ]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(x_fine, np.exp(lam * x_fine), color="#111111", linewidth=2.3, label="Solusi Eksak exp(-15x)")
    for (_, _, xs_e, ys_e), (col, st, lbl) in zip(explicit_runs, styles):
        ax.plot(xs_e, ys_e, st, color=col, linewidth=1.9, markersize=4.5, label=lbl)
    ax.axhline(0.0, color="#666666", linewidth=0.9)
    ax.set_title("Skenario 2A: Stabilitas Explicit Euler pada y' = -15y (h_kritis = 0.1333)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y(x)", fontsize=11)
    ax.set_ylim(-4.5, 4.5)
    ax.legend(frameon=True, fontsize=8.8, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Analisis Stabilitas Variasi h Eksplisit.png", dpi=200)
    plt.close(fig)

    # Visualisasi 2B (Terpisah): Explicit (Divergen) vs Backward Euler (A-Stable) pada h = 0.15
    h_stiff = 0.15
    xs_e2, ys_e2 = euler.solve_ode_euler(f, 0.0, 1.0, 2.0, h_stiff, method="explicit")
    xs_b2, ys_b2 = euler.solve_ode_euler(f, 0.0, 1.0, 2.0, h_stiff, method="backward")
    x_fine2 = np.linspace(0.0, 2.0, 300)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(x_fine2, np.exp(lam * x_fine2), color="#111111", linewidth=2.3, label="Solusi Eksak exp(-15x)")
    ax.plot(xs_e2, ys_e2, "o--", color="#d62728", linewidth=2.0, markersize=5, label="Explicit Euler (Tidak Stabil, |1+h*lam|=1.25)")
    ax.plot(xs_b2, ys_b2, "s-", color="#2ca02c", linewidth=2.1, markersize=5, label="Backward Euler (A-Stable, |1/(1-h*lam)|=0.31)")
    ax.axhline(0.0, color="#666666", linewidth=0.9)
    ax.set_title("Skenario 2B: Uji Stiff y' = -15y pada h = 0.15 (> h_kritis): Explicit vs Backward", fontsize=12.2, fontweight="bold", pad=10)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y(x)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.2, loc="lower left")
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Analisis Stabilitas Persamaan Stiff.png", dpi=200)
    plt.close(fig)


def eksperimen_logistik_nonlinear() -> None:
    """
    Skenario 3: Memodelkan PDB non-linear pertumbuhan logistik dy/dt = r*y*(1 - y/K)
    dan membandingkan Explicit Euler vs Backward Euler (Newton-Raphson) terhadap solusi eksak.
    """
    print("\n" + "=" * 78)
    print("SKENARIO 3: PERTUMBUHAN LOGISTIK NON-LINEAR dy/dt = r*y*(1 - y/K)")
    print("Parameter: r = 1.2, K = 100.0, y(0) = 5.0, t in [0, 8]")
    print("=" * 78)
    r = 1.2
    K = 100.0
    y0 = 5.0
    t_end = 8.0

    # Rumus PDB logistik dan solusi analitik eksaknya
    f_log = lambda t, y: r * y * (1.0 - y / K)
    df_dy_log = lambda t, y: r * (1.0 - 2.0 * y / K)
    exact_log = lambda t: K / (1.0 + ((K - y0) / y0) * math.exp(-r * t))

    runs = [
        ("Explicit Euler (h = 0.50)", "explicit", 0.50, "#d62728", "o--"),
        ("Backward Euler (h = 0.50)", "backward", 0.50, "#2ca02c", "^:"),
        ("Explicit Euler (h = 0.10)", "explicit", 0.10, "#1f77b4", "-"),
    ]

    t_fine = np.linspace(0.0, t_end, 300)
    y_fine = [exact_log(t) for t in t_fine]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_fine, y_fine, color="#111111", linewidth=2.4, label="Solusi Eksak Logistik")

    for label, method, h, color, style in runs:
        ts, ys = euler.solve_ode_euler(f_log, 0.0, y0, t_end, h, method=method, df_dy=df_dy_log)
        metrics = euler.compute_error_metrics([exact_log(t) for t in ts], ys)
        print(
            f"  {label:<27} | y(8)={ys[-1]:7.3f} (Eksak={exact_log(t_end):7.3f}) | "
            f"RMSE={metrics['rmse']:.4f} | MaxErr={metrics['max_error']:.4f}"
        )
        ax.plot(ts, ys, style, color=color, linewidth=2.0, markersize=5, label=f"{label} (RMSE={metrics['rmse']:.2f})")

    ax.axhline(K, color="#7f8c8d", linestyle="--", linewidth=1.2, label=f"Kapasitas Tampung K = {K:.0f}")
    ax.set_title("Skenario 3: Solusi PDB Pertumbuhan Logistik Non-Linear y' = 1.2y(1 - y/100)", fontsize=12.2, fontweight="bold", pad=10)
    ax.set_xlabel("Waktu (t)", fontsize=11)
    ax.set_ylabel("Populasi y(t)", fontsize=11)
    ax.set_ylim(0.0, 112.0)
    ax.legend(frameon=True, fontsize=9.2, loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Analisis Pertumbuhan Logistik Nonlinear.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Menjalankan ketiga skenario eksperimen matematis mandiri Metode Euler."""
    eksperimen_konvergensi()
    eksperimen_stabilitas_stiff()
    eksperimen_logistik_nonlinear()
    print(f"\nSeluruh visualisasi eksperimen tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
