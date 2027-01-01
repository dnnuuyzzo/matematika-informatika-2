import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

svd_lib = importlib.import_module("LIBRARY - (Singular Value Decomposition) Math Library")


def solve_and_plot(A: np.ndarray, b: np.ndarray, x_exact: np.ndarray, title_tag: str, prefix: str) -> None:
    _, s, _ = svd_lib.complex_svd(A, full_matrices=True)
    x_opt = svd_lib.least_squares_solution(A, b)
    residu = A @ x_opt - b
    ver = svd_lib.verify_svd_properties(A)
    print(f"\n[{title_tag}] Unitary/Recon Passed={ver['passed']} | ||Ax-b||={np.linalg.norm(residu):.6f} | ||x-x*||={np.linalg.norm(x_opt - x_exact):.2e}")

    # 1. Complex plane
    fig1, ax1 = plt.subplots(figsize=(7.5, 6.2))
    ax1.scatter(x_opt.real, x_opt.imag, c="#E53935", edgecolor="black", s=110, zorder=5, label="Solusi SVD")
    for j, val in enumerate(x_opt):
        ax1.annotate(f"$x_{j+1}$", (val.real, val.imag), xytext=(6, 6), textcoords="offset points", fontweight="bold")
    ax1.axhline(0, color="black", lw=1)
    ax1.axvline(0, color="black", lw=1)
    ax1.set_title(f"Sebaran Solusi di Bidang Kompleks ({title_tag})", fontweight="bold")
    ax1.set_xlabel("Bagian Riil")
    ax1.set_ylabel("Bagian Imajiner")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / f"VISUALISASI - (Singular Value Decomposition) {prefix} Solusi Kompleks.png", dpi=150)
    plt.close(fig1)

    # 2. Magnitudes
    mags = np.abs(x_opt)
    fig2, ax2 = plt.subplots(figsize=(8, 4.8))
    bars = ax2.bar([f"$x_{j+1}$" for j in range(len(x_opt))], mags, color="#1976D2", edgecolor="black", alpha=0.85, width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    ax2.set_title(f"Magnitudo Solusi |x_j| ({title_tag})", fontweight="bold")
    ax2.set_xlabel("Variabel")
    ax2.set_ylabel("|x_j|")
    ax2.set_ylim(0, max(mags) * 1.18)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / f"VISUALISASI - (Singular Value Decomposition) {prefix} Magnitudo Solusi.png", dpi=150)
    plt.close(fig2)

    # 3. Singular values
    fig3, ax3 = plt.subplots(figsize=(8, 4.8))
    bars_s = ax3.bar([f"$\\sigma_{i+1}$" for i in range(len(s))], s, color="#388E3C", edgecolor="black", alpha=0.85, width=0.55)
    for bar in bars_s:
        h = bar.get_height()
        ax3.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    ax3.set_title(f"Nilai Singular Matriks Koefisien ({title_tag})", fontweight="bold")
    ax3.set_xlabel("Nilai Singular")
    ax3.set_ylabel("Skala")
    ax3.set_ylim(0, max(s) * 1.18)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.6)
    fig3.tight_layout()
    fig3.savefig(VIS_DIR / f"VISUALISASI - (Singular Value Decomposition) {prefix} Nilai Singular.png", dpi=150)
    plt.close(fig3)

    # 4. Residuals
    abs_res = np.abs(residu)
    fig4, ax4 = plt.subplots(figsize=(8, 4.8))
    bars_e = ax4.bar([f"Pers.{i+1}" for i in range(len(abs_res))], abs_res, color="#F57F17", edgecolor="black", alpha=0.85, width=0.55)
    for bar in bars_e:
        h = bar.get_height()
        ax4.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    ax4.set_title(f"Galat Residu per Persamaan |(Ax - b)_i| ({title_tag})", fontweight="bold")
    ax4.set_xlabel("Persamaan")
    ax4.set_ylabel("Besar Galat")
    ax4.set_ylim(0, max(abs_res) * 1.2 + 0.05)
    ax4.grid(True, axis="y", linestyle=":", alpha=0.6)
    fig4.tight_layout()
    fig4.savefig(VIS_DIR / f"VISUALISASI - (Singular Value Decomposition) {prefix} Residu Persamaan.png", dpi=150)
    plt.close(fig4)


def main() -> None:
    A1 = np.array([[1j, 0, -1, 0, 1], [1, 1, -1j, 0, 0], [2, 0, 5j, 0, 0], [0, 2j, 2, 0, 0], [0, 0, 0, 1, 1], [1j, 1j, 0, 0, 0]], dtype=complex)
    b1 = np.array([3, 4j, -3j, -5, 5, -3], dtype=complex)
    solve_and_plot(A1, b1, np.array([113j, 93j, -88, 119, 241], dtype=complex) / 72.0, "Contoh 1 (6x5)", "Contoh 1")

    A2 = np.array([[1, 0, 0, 0, 0, 1j, 0], [0, 1, 0, 0, 0, -1j, 0], [0, 1, 1j, 0, 0, 1j, 0], [0, 0, 1, 1, 0, 0, 0], [1j, 0, 0, 0, 1, 1, 0], [0, 0, 0, 2, 0, 1, 0], [-1, 0, 0, 1j, 0, 0, 1j], [1, 0, 1j, 0, 0, 0, 0]], dtype=complex)
    b2 = np.array([3j, 1j, 7j, 5, 2, 5, 3j, 5j], dtype=complex)
    solve_and_plot(A2, b2, np.array([164j, 230j, 316, 175, 226, 132, 280], dtype=complex) / 97.0, "Contoh 2 (8x7)", "Contoh 2")
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
