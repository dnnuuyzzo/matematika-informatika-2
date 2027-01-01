import csv
import importlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Eigenvalue dan Eigenvector) Math Library")


def plot_ahp_matriks(matriks, faktor, path):
    arr = np.array(matriks, dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=150)
    im = ax.imshow(arr, cmap="YlOrRd", aspect="auto")
    fig.colorbar(im, ax=ax, shrink=0.85)
    for i in range(len(faktor)):
        for j in range(len(faktor)):
            ax.text(j, i, f"{arr[i, j]:.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(faktor)))
    ax.set_xticklabels(faktor, rotation=20, ha="right")
    ax.set_yticks(range(len(faktor)))
    ax.set_yticklabels(faktor)
    ax.set_title("Matriks Perbandingan Berpasangan AHP", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ahp_bobot(faktor, bobot, cr, path):
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=150)
    persen = [b * 100.0 for b in bobot]
    bars = ax.bar(faktor, persen, color="#2563EB", edgecolor="#1E3A8A")
    for bar, val in zip(bars, persen):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(persen) * 1.18)
    ax.set_ylabel("Bobot Prioritas (%)")
    ax.set_title(f"Bobot Prioritas Faktor Pemilihan Tempat Makan (CR = {cr:.4f})", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pca_proyeksi(X_pca, y, target_names, path):
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=150)
    warna = ["#EF4444", "#10B981", "#3B82F6"]
    for idx, nama in enumerate(target_names):
        mask = y == idx
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], color=warna[idx], label=nama, alpha=0.82, edgecolors="white", s=45)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("Proyeksi 2D Dataset Iris Menggunakan PCA (Jacobi Eigen)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pca_variance(var_ratio, path):
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    komponen = [f"PC{i + 1}" for i in range(len(var_ratio))]
    persen = [v * 100.0 for v in var_ratio]
    bars = ax.bar(komponen, persen, color="#059669", edgecolor="#064E3B")
    for bar, val in zip(bars, persen):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(persen) * 1.18)
    ax.set_ylabel("Explained Variance (%)")
    ax.set_title("Rasio Variansi Komponen Utama Dataset Iris", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pca_eigenvectors(evecs, path):
    arr = np.array(evecs, dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=150)
    im = ax.imshow(arr, cmap="coolwarm", aspect="auto")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fitur = ["Sepal L", "Sepal W", "Petal L", "Petal W"]
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{arr[i, j]:.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(arr.shape[1]))
    ax.set_xticklabels([f"PC{i + 1}" for i in range(arr.shape[1])])
    ax.set_yticks(range(len(fitur)))
    ax.set_yticklabels(fitur)
    ax.set_title("Heatmap Vektor Eigen Matriks Kovarians Iris", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    faktor = ["Lokasi", "Harga", "Cita Rasa", "Suasana"]
    matriks_ahp = [
        [1.0, 2.0, 0.5, 3.0],
        [0.5, 1.0, 1.0 / 3.0, 2.0],
        [2.0, 3.0, 1.0, 4.0],
        [1.0 / 3.0, 0.5, 0.25, 1.0],
    ]
    bobot, lambda_max, ci, cr = math_lib.hitung_bobot_ahp(matriks_ahp)
    ev_power, vec_power = math_lib.power_iteration(matriks_ahp)

    plot_ahp_matriks(matriks_ahp, faktor, VIS_DIR / "VISUALISASI - (Eigenvalue dan Eigenvector) Matriks Perbandingan AHP.png")
    plot_ahp_bobot(faktor, bobot, cr, VIS_DIR / "VISUALISASI - (Eigenvalue dan Eigenvector) Bobot Prioritas AHP.png")

    iris = datasets.load_iris()
    X_list = iris.data.tolist()
    cov, _, X_centered = math_lib.matriks_kovarians(X_list)
    evals, evecs = math_lib.jacobi_eigen_simetris(cov)
    total_var = sum(evals)
    var_ratio = [v / total_var for v in evals]

    proj_2d = np.array(X_centered) @ np.array(evecs)[:, :2]
    plot_pca_proyeksi(proj_2d, iris.target, iris.target_names, VIS_DIR / "VISUALISASI - (Eigenvalue dan Eigenvector) Proyeksi PCA Iris 2D.png")
    plot_pca_variance(var_ratio, VIS_DIR / "VISUALISASI - (Eigenvalue dan Eigenvector) Explained Variance PCA.png")
    plot_pca_eigenvectors(evecs, VIS_DIR / "VISUALISASI - (Eigenvalue dan Eigenvector) Heatmap Vektor Eigen Iris.png")

    csv_path = OUT_DIR / "DATA - (Eigenvalue dan Eigenvector) Ringkasan AHP dan PCA.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Kategori", "Komponen", "Nilai"])
        for nama_f, b in zip(faktor, bobot):
            writer.writerow(["AHP Bobot", nama_f, f"{b:.6f}"])
        writer.writerow(["AHP Konsistensi", "lambda_max", f"{lambda_max:.6f}"])
        writer.writerow(["AHP Konsistensi", "CR", f"{cr:.6f}"])
        for i, (ev, vr) in enumerate(zip(evals, var_ratio), 1):
            writer.writerow(["PCA Eigenvalue", f"PC{i}", f"{ev:.6f} ({vr * 100:.2f}%)"])

    json_path = OUT_DIR / "DATA - (Eigenvalue dan Eigenvector) Ringkasan AHP dan PCA.json"
    json_path.write_text(json.dumps({
        "ahp": {"faktor": faktor, "bobot": bobot, "lambda_max": lambda_max, "ci": ci, "cr": cr, "power_lambda": ev_power, "power_vec": vec_power},
        "pca": {"eigenvalues": evals, "explained_variance_ratio": var_ratio},
    }, indent=2), encoding="utf-8")

    print("SIMULASI EIGENVALUE DAN EIGENVECTOR (AHP & PCA)")
    print(f"AHP lambda_max={lambda_max:.4f} | CR={cr:.4f} | PCA PC1+PC2={(var_ratio[0] + var_ratio[1]) * 100:.2f}%")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
