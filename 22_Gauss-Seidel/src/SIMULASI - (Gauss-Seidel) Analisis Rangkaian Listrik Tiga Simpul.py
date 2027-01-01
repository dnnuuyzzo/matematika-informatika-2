import csv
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
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Gauss-Seidel) Math Library")


def plot_konvergensi_arus(riw_j, riw_gs, eksak, path):
    arr_j, arr_gs = np.array(riw_j), np.array(riw_gs)
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=150)
    warna = ["#2563EB", "#16A34A", "#EA580C"]
    for i in range(3):
        ax.plot(range(len(arr_j)), arr_j[:, i], "o--", color=warna[i], alpha=0.75, label=f"Jacobi I{i + 1}")
        ax.plot(range(len(arr_gs)), arr_gs[:, i], "s-", color=warna[i], lw=2.2, label=f"Gauss-Seidel I{i + 1}")
        ax.axhline(eksak[i], color=warna[i], linestyle=":", alpha=0.45)
    ax.set_xlabel("Iterasi (k)")
    ax.set_ylabel("Arus Listrik (Ampere)")
    ax.set_title("Perbandingan Konvergensi Arus Listrik (Jacobi vs Gauss-Seidel)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(ncol=2, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_penurunan_error(err_j, err_gs, tol, path):
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=150)
    ax.semilogy(range(1, len(err_j) + 1), err_j, "o-", color="#DC2626", lw=2, label="Jacobi")
    ax.semilogy(range(1, len(err_gs) + 1), err_gs, "s-", color="#2563EB", lw=2, label="Gauss-Seidel")
    ax.axhline(tol, color="#7C3AED", linestyle="--", label=f"Toleransi ({tol})")
    ax.set_xlabel("Iterasi (k)")
    ax.set_ylabel("Galat Maksimum (Skala Log)")
    ax.set_title("Kurva Penurunan Galat Rangkaian Listrik Tiga Simpul", fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    A = [[4.0, -1.0, 1.0], [-1.0, 3.0, -1.0], [1.0, -1.0, 2.0]]
    b = [10.0, 15.0, 10.0]
    x0 = [0.0, 0.0, 0.0]
    tol = 0.001

    dom, _ = math_lib.cek_dominansi_diagonal(A)
    eksak = math_lib.selesaikan_spl_gauss(A, b)
    sol_j, riw_j, err_j = math_lib.iterasi_jacobi(A, b, x0, tol=tol, max_iter=30)
    sol_gs, riw_gs, err_gs = math_lib.iterasi_gauss_seidel(A, b, x0, tol=tol, max_iter=30)

    plot_konvergensi_arus(riw_j, riw_gs, eksak, VIS_DIR / "VISUALISASI - (Gauss-Seidel) Perbandingan Konvergensi Arus.png")
    plot_penurunan_error(err_j, err_gs, tol, VIS_DIR / "VISUALISASI - (Gauss-Seidel) Penurunan Galat Logaritmik.png")

    csv_path = OUT_DIR / "DATA - (Gauss-Seidel) Hasil Iterasi Rangkaian Listrik.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metode", "Iterasi", "I1 (A)", "I2 (A)", "I3 (A)", "Residu"])
        writer.writerow(["Analitik Gauss", 0, f"{eksak[0]:.6f}", f"{eksak[1]:.6f}", f"{eksak[2]:.6f}", f"{math_lib.cek_residu(A, b, eksak):.2e}"])
        writer.writerow(["Gauss-Seidel", len(err_gs), f"{sol_gs[0]:.6f}", f"{sol_gs[1]:.6f}", f"{sol_gs[2]:.6f}", f"{math_lib.cek_residu(A, b, sol_gs):.2e}"])
        writer.writerow(["Jacobi", len(err_j), f"{sol_j[0]:.6f}", f"{sol_j[1]:.6f}", f"{sol_j[2]:.6f}", f"{math_lib.cek_residu(A, b, sol_j):.2e}"])

    print("SIMULASI GAUSS-SEIDEL RANGKAIAN LISTRIK 3 SIMPUL")
    print(f"Dominan Diagonal: {dom} | Gauss-Seidel={len(err_gs)} iter | Jacobi={len(err_j)} iter")
    print(f"Solusi Eksak: {[round(v, 4) for v in eksak]}")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
