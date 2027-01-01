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

math_lib = importlib.import_module("LIBRARY - (Iterasi Jacobi) Math Library")


def plot_konvergensi_variabel(hist_j, hist_gs, solusi_eksak, judul, path):
    arr_j = np.array(hist_j)
    arr_gs = np.array(hist_gs)
    warna = ["#1D4ED8", "#15803D", "#DC2626", "#D97706"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)

    for i in range(arr_j.shape[1]):
        ax.plot(range(len(arr_j)), arr_j[:, i], "o-", color=warna[i % len(warna)], lw=1.6, markersize=4, label=f"Jacobi x{i + 1}")
        ax.plot(range(len(arr_gs)), arr_gs[:, i], "x--", color=warna[i % len(warna)], lw=1.6, markersize=5, label=f"Gauss-Seidel x{i + 1}")
        if solusi_eksak is not None:
            ax.axhline(solusi_eksak[i], color="#6B7280", linestyle=":", alpha=0.45)

    ax.set_title(f"Konvergensi Variabel - {judul}", fontweight="bold")
    ax.set_xlabel("Iterasi (k)")
    ax.set_ylabel("Nilai Pendekatan")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_penurunan_error(err_j, err_gs, judul, path):
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=150)
    if len(err_j) > 0:
        ax.plot(range(1, len(err_j) + 1), [max(e, 1e-16) for e in err_j], "s-", color="#2563EB", lw=2, label="Galat Jacobi")
    if len(err_gs) > 0:
        ax.plot(range(1, len(err_gs) + 1), [max(e, 1e-16) for e in err_gs], "^-", color="#DC2626", lw=2, label="Galat Gauss-Seidel")
    ax.set_yscale("log")
    ax.set_title(f"Laju Penurunan Galat (Norm-L2) - {judul}", fontweight="bold")
    ax.set_xlabel("Iterasi (k)")
    ax.set_ylabel("Error Norm (Skala Log)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def jalankan_kasus(nama, kode_file, A, b, solusi_eksak, x0=None, max_iter=30):
    dom = math_lib.periksa_dominan_diagonal(A)
    status_j, status_gs = "Konvergen", "Konvergen"
    try:
        sol_j, hist_j, err_j = math_lib.iterasi_jacobi(A, b, x0=x0, tol=1e-5, max_iter=max_iter)
    except RuntimeError:
        status_j = "Divergen"
        sol_j, hist_j, err_j = [0.0] * len(b), [[0.0] * len(b)], []

    try:
        sol_gs, hist_gs, err_gs = math_lib.iterasi_gauss_seidel(A, b, x0=x0, tol=1e-5, max_iter=max_iter)
    except RuntimeError:
        status_gs = "Divergen"
        sol_gs, hist_gs, err_gs = [0.0] * len(b), [[0.0] * len(b)], []

    plot_konvergensi_variabel(hist_j, hist_gs, solusi_eksak, nama, VIS_DIR / f"VISUALISASI - (Iterasi Jacobi) Konvergensi {kode_file}.png")
    if len(err_j) > 0 or len(err_gs) > 0:
        plot_penurunan_error(err_j, err_gs, nama, VIS_DIR / f"VISUALISASI - (Iterasi Jacobi) Galat {kode_file}.png")

    return {
        "kasus": nama,
        "dominan_diagonal": dom,
        "status_jacobi": status_j,
        "iter_jacobi": len(err_j),
        "status_gs": status_gs,
        "iter_gs": len(err_gs),
        "solusi_gs": [round(v, 6) for v in sol_gs],
    }


def main():
    kasus_list = [
        ("SPL Homogen Trivial", "Homogen Trivial", [[1, -1, 0, 0], [-1, 4, -2, 0], [1, -3, 5, -2], [-1, 4, -3, 2]], [0, 0, 0, 0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], 30),
        ("SPL Non-Homogen", "Non Homogen", [[4, 1, -1], [1, 4, 1], [1, -1, 4]], [1, 2, 3], [13 / 35, 8 / 35, 5 / 7], None, 20),
        ("SPL Tidak Dominan Diagonal", "Divergen", [[1, 3], [3, 1]], [5, 5], [1.25, 1.25], None, 12),
        ("SPL Penataan Ulang", "Penataan Ulang", [[3, 1], [1, 3]], [5, 5], [1.25, 1.25], None, 20),
    ]

    ringkasan = [jalankan_kasus(*k) for k in kasus_list]
    csv_path = OUT_DIR / "DATA - (Iterasi Jacobi) Ringkasan Konvergensi SPL.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Kasus", "Dominan Diagonal", "Status Jacobi", "Iterasi Jacobi", "Status Gauss-Seidel", "Iterasi Gauss-Seidel"])
        for r in ringkasan:
            writer.writerow([r["kasus"], r["dominan_diagonal"], r["status_jacobi"], r["iter_jacobi"], r["status_gs"], r["iter_gs"]])

    print("SIMULASI ITERASI JACOBI DAN GAUSS-SEIDEL")
    for r in ringkasan:
        print(f"{r['kasus']:28s} | Dom={str(r['dominan_diagonal']):5s} | Jacobi={r['status_jacobi']} ({r['iter_jacobi']} iter) | GS={r['status_gs']} ({r['iter_gs']} iter)")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
