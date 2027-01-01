"""
Eksperimen Matematis Mandiri: Pembuktian Konsep Konvergensi & Lintasan Gradient Descent.

Skrip ini memverifikasi dua properti teoretis fundamental Gradient Descent secara
murni matematis menggunakan fungsi minimize_1d dan minimize_nd dari pustaka lib/:

SKENARIO 1 — Optimisasi Kuadratik Konveks 1D (Analisis Syarat Stabilitas Learning Rate):
    RUMUS MATEMATIS:
        f(x)  = (x - 3)^2 + 2,     x* = 3,   f(x*) = 2
        f'(x) = 2(x - 3),          L  = f''(x) = 2  (konstanta Lipschitz gradien)
        x_{t+1} = x_t - alpha * f'(x_t)  =>  (x_{t+1} - 3) = (1 - 2 * alpha) * (x_t - 3)
        Batas kestabilan konvergensi: |1 - 2 * alpha| < 1  <=>  0 < alpha < 2 / L = 1.0
    Variasi alpha in {0.05, 0.20, 0.85, 1.05} membuktikan:
        - alpha = 0.05 : konvergensi lambat monoton
        - alpha = 0.20 : konvergensi cepat dan stabil
        - alpha = 0.85 : osilasi teredam menuju minimum
        - alpha = 1.05 : osilasi divergen karena alpha > 2/L = 1.0

SKENARIO 2 — Optimisasi Lembah Elips 2D (Batch GD vs Momentum vs Adam):
    RUMUS MATEMATIS:
        f(x, y)       = x^2 + 10 y^2,    (x*, y*) = (0, 0),   f(0, 0) = 0
        nabla f(x, y) = [2x, 20y]^T,     bilangan kondisi kappa = L / mu = 20 / 2 = 10
    Membandingkan lintasan osilasi zigzag Batch GD melawan percepatan Momentum dan
    skala adaptif Adam pada kontur elips sempit.
"""

import importlib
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

gd = importlib.import_module("LIBRARY - (Gradient Descent) Math Library")
plt.style.use("seaborn-v0_8-whitegrid")


def eksperimen_1d_kuadratik() -> None:
    """
    Skenario 1: Membuktikan batas kestabilan learning rate alpha < 2/L = 1.0 pada
    fungsi kuadratik konveks f(x) = (x - 3)^2 + 2 dengan x0 = -1.0.
    """
    print("=" * 76)
    print("SKENARIO 1: OPTIMISASI KUADRATIK KONVEKS 1D f(x) = (x - 3)^2 + 2 (L = 2)")
    print("Syarat kestabilan teoretis: 0 < alpha < 2/L = 1.0 (x* = 3.0, f(x*) = 2.0)")
    print("=" * 76)

    # Definisi fungsi objektif dan turunan eksaknya
    f_1d = lambda x: (x - 3.0) ** 2 + 2.0
    grad_1d = lambda x: 2.0 * (x - 3.0)
    x0 = -1.0
    n_iter = 25

    configs = [
        (0.05, "alpha = 0.05 (Lambat Monoton)", "#1f77b4", "-o"),
        (0.20, "alpha = 0.20 (Cepat & Stabil)", "#2ca02c", "-s"),
        (0.85, "alpha = 0.85 (Osilasi Teredam)", "#ff7f0e", "--^"),
        (1.05, "alpha = 1.05 (Divergen, alpha > 2/L)", "#d62728", ":d"),
    ]

    results = []
    print(f"{'alpha':>7} | {'1 - 2*alpha':>11} | {'x_akhir':>11} | {'f(x_akhir)':>12} | {'|x - x*|':>10} | Status")
    print("-" * 76)

    for alpha, label, color, style in configs:
        res = gd.minimize_1d(
            f_1d, x0=x0, grad_f=grad_1d, learning_rate=alpha, n_iterations=n_iter, tol=0.0
        )
        factor = 1.0 - 2.0 * alpha
        err = abs(res["x_opt"] - 3.0)
        if abs(factor) >= 1.0:
            status = "DIVERGEN"
        elif factor < 0.0:
            status = "KONVERGEN (OSILASI)"
        elif err < 1e-2:
            status = "KONVERGEN CEPAT"
        else:
            status = "KONVERGEN LAMBAT"
        print(f"{alpha:7.2f} | {factor:+11.2f} | {res['x_opt']:11.4f} | {res['f_opt']:12.4f} | {err:10.4f} | {status}")
        results.append((alpha, label, color, style, res))

    # Visualisasi 1A (Terpisah): Evolusi lintasan x_t terhadap iterasi
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for _, label, color, style, res in results:
        iters = list(range(len(res["x_history"])))
        ax.plot(iters, res["x_history"], style, color=color, linewidth=2.0, markersize=4.5, label=label)
    ax.axhline(3.0, color="#111111", linestyle="--", linewidth=1.4, label="Minimum Eksak x* = 3.0")
    ax.set_title("Skenario 1: Lintasan x_t pada f(x) = (x - 3)^2 + 2 (Batas alpha = 2/L = 1.0)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Iterasi (t)", fontsize=11)
    ax.set_ylabel("Nilai Parameter x_t", fontsize=11)
    ax.set_ylim(-42.0, 46.0)
    ax.legend(frameon=True, fontsize=9.2, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Matematis 1D Lintasan x.png", dpi=200)
    plt.close(fig)

    # Visualisasi 1B (Terpisah): Evolusi galat fungsi objektif f(x_t) - f(x*) skala log
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for _, label, color, style, res in results:
        iters = list(range(len(res["f_history"])))
        gaps = [max(val - 2.0, 1e-16) for val in res["f_history"]]
        ax.semilogy(iters, gaps, style, color=color, linewidth=2.0, markersize=4.5, label=label)
    ax.set_title("Skenario 1: Penurunan Galat Objektif f(x_t) - f(x*) (Skala Log)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Iterasi (t)", fontsize=11)
    ax.set_ylabel("Selisih Objektif f(x_t) - f(x*)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.5, loc="lower left")
    ax.grid(True, which="both", linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Matematis 1D Nilai Fungsi.png", dpi=200)
    plt.close(fig)


def eksperimen_2d_lembah_elips() -> None:
    """
    Skenario 2: Membandingkan Batch GD, Momentum, dan Adam pada lembah elips
    ill-conditioned f(x, y) = x^2 + 10y^2 (kappa = 10) dari titik awal (4.0, 2.0).
    """
    print("\n" + "=" * 76)
    print("SKENARIO 2: LEMBAH ELIPS 2D f(x, y) = x^2 + 10y^2 (kappa = 10)")
    print("Titik awal (x0, y0) = (4.0, 2.0), Minimum global (x*, y*) = (0.0, 0.0)")
    print("=" * 76)

    # Rumus fungsi objektif dan vektor gradien eksak
    f_2d = lambda v: v[0] ** 2 + 10.0 * (v[1] ** 2)
    grad_2d = lambda v: [2.0 * v[0], 20.0 * v[1]]
    x0 = [4.0, 2.0]
    n_iter = 80

    opt_configs = [
        ("Batch GD (alpha=0.095)", "gd", 0.095, 0.0, "#d62728", "-o"),
        ("Momentum (alpha=0.22, beta=0.75)", "momentum", 0.22, 0.75, "#1f77b4", "-s"),
        ("Adam (alpha=0.35)", "adam", 0.35, 0.0, "#2ca02c", "-^"),
    ]

    trajectories = []
    print(f"{'Optimizer':<34} | {'x_akhir':>10} | {'y_akhir':>10} | {'f(x, y) akhir':>14}")
    print("-" * 76)
    for label, opt_name, lr, beta_val, color, style in opt_configs:
        res = gd.minimize_nd(
            f_2d, x0=x0, grad_f=grad_2d, learning_rate=lr, n_iterations=n_iter,
            optimizer=opt_name, beta=beta_val if beta_val > 0 else 0.9, tol=0.0,
        )
        x_end, y_end = res["x_opt"]
        print(f"{label:<34} | {x_end:10.5f} | {y_end:10.5f} | {res['f_opt']:14.6e}")
        trajectories.append((label, color, style, res))

    # Visualisasi 2A (Terpisah): Plot Kontur f(x, y) dan Lintasan 3 Optimizer
    xg = np.linspace(-1.4, 4.6, 260)
    yg = np.linspace(-2.4, 2.5, 260)
    XX, YY = np.meshgrid(xg, yg)
    ZZ = XX ** 2 + 10.0 * (YY ** 2)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    levels = [0.2, 0.8, 2.0, 4.5, 9.0, 16.0, 26.0, 40.0, 60.0]
    cs = ax.contour(XX, YY, ZZ, levels=levels, cmap="Greys", linewidths=1.1, alpha=0.85)
    ax.clabel(cs, inline=True, fontsize=8, fmt="%.1f")

    for label, color, style, res in trajectories:
        pts = np.asarray(res["x_history"], dtype=float)
        ax.plot(pts[:, 0], pts[:, 1], style, color=color, linewidth=1.9, markersize=3.5, markevery=3, label=label)

    ax.scatter([4.0], [2.0], color="#111111", s=70, zorder=6, label="Titik Awal (4, 2)")
    ax.scatter([0.0], [0.0], color="#ffbf00", edgecolor="#111111", marker="*", s=180, zorder=7, label="Minimum Global (0, 0)")
    ax.set_title("Skenario 2: Kontur & Lintasan Optimizer pada f(x, y) = x^2 + 10y^2", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_xlim(-1.4, 4.6)
    ax.set_ylim(-2.4, 2.5)
    ax.legend(frameon=True, fontsize=8.8, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Matematis 2D Kontur dan Lintasan Optimizer.png", dpi=200)
    plt.close(fig)

    # Visualisasi 2B (Terpisah): Penurunan Nilai Fungsi f(x_t, y_t) terhadap Iterasi
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for label, color, style, res in trajectories:
        iters = list(range(len(res["f_history"])))
        vals = [max(v, 1e-16) for v in res["f_history"]]
        ax.semilogy(iters, vals, style, color=color, linewidth=2.1, markersize=4.0, markevery=5, label=label)
    ax.set_title("Skenario 2: Penurunan Nilai Fungsi f(x, y) = x^2 + 10y^2 (Skala Log)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Iterasi (t)", fontsize=11)
    ax.set_ylabel("Nilai Fungsi Objektif f(x_t, y_t)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.8, loc="upper right")
    ax.grid(True, which="both", linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Matematis 2D Penurunan Nilai Fungsi.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Menjalankan seluruh eksperimen matematis mandiri 1D dan 2D."""
    eksperimen_1d_kuadratik()
    eksperimen_2d_lembah_elips()
    print(f"\nSeluruh visualisasi eksperimen matematis tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
