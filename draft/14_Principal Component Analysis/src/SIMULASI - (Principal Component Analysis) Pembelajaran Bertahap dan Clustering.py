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

pca_lib = importlib.import_module("LIBRARY - (Principal Component Analysis) Math Library")
MM = pca_lib.MatrixMath


def main() -> None:
    print("SIMULASI PEMBELAJARAN PCA, GAP STATISTIC, DAN K-MEANS")
    data = np.array([[10.0], [12.0], [11.0], [13.0], [12.5], [100.0]])
    data_z, mean_w, std_w = MM.zscore(MM.winsorize_iqr(data))
    print(f"[Tahap 1] Winsorized Mean={mean_w[0]:.2f}, Std={std_w[0]:.2f}, Z={np.round(data_z.ravel(), 2)}")

    rng = np.random.RandomState(42)
    x1 = rng.randn(40) * 4
    X_toy = np.column_stack([x1, x1 * 1.5 + rng.randn(40) * 0.5, rng.randn(40) * 0.5])
    X_z, _, _ = MM.zscore(X_toy)
    evals, _ = MM.eigendecomposition(X_z)
    print(f"[Tahap 2] Eigenvalues: {np.round(evals, 4)} | Retained (>1): {int(np.sum(evals > 1.0))}")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(range(1, len(evals) + 1), evals, "o-", color="teal", linewidth=2, markersize=8)
    ax.axhline(1.0, color="red", linestyle="--", label="Kaiser Criterion (Eigenvalue = 1)")
    ax.set_title("Scree Plot Analisis Komponen Utama (Data Sintetis)", fontweight="bold")
    ax.set_xlabel("Komponen Utama (PC)")
    ax.set_ylabel("Eigenvalue")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Simulasi Scree Plot.png", dpi=150)
    plt.close(fig)

    X_2d = np.array([[1.0, 1.5], [1.5, 2.0], [2.0, 1.0], [7.0, 8.0], [7.5, 7.5], [8.0, 8.5]])
    labels, centroids, inertia = MM.kmeans(X_2d, k=2, n_init=5)
    print(f"[Tahap 3] K-Means 2D Inertia={inertia:.4f}")
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="viridis", s=100, edgecolor="k", label="Data")
    ax.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=200, label="Centroid")
    ax.set_title("Simulasi K-Means Clustering 2D", fontweight="bold")
    ax.set_xlabel("Fitur X1")
    ax.set_ylabel("Fitur X2")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Simulasi KMeans 2D.png", dpi=150)
    plt.close(fig)

    X_cl = np.vstack([rng.randn(30, 2), rng.randn(30, 2) + [6, 6], rng.randn(30, 2) + [0, 6]])
    k_r, gaps, sks, opt_k = MM.gap_statistic(X_cl, k_range=range(1, 6), n_refs=10)
    print(f"[Tahap 4] Gap Statistic K Optimal={opt_k}")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(k_r, gaps, yerr=sks, fmt="-o", color="darkcyan", capsize=5, linewidth=2)
    ax.axvline(opt_k, color="crimson", linestyle="--", label=f"Optimal K = {opt_k}")
    ax.set_title("Gap Statistic untuk Penentuan K Optimal (Simulasi)", fontweight="bold")
    ax.set_xlabel("Jumlah Klaster (K)")
    ax.set_ylabel("Gap Statistic")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Simulasi Gap Statistic.png", dpi=150)
    plt.close(fig)

    df, _ = pca_lib.load_wdbc()
    X_wdbc, _, _ = MM.zscore(MM.winsorize_iqr(df.values))
    T_pca, _, _, _ = MM.pca_transform(X_wdbc, 2)
    ks = [2, 3, 4, 5, 6]
    dbi_z = [MM.davies_bouldin_score(X_wdbc, MM.kmeans(X_wdbc, k, n_init=10)[0]) for k in ks]
    dbi_p = [MM.davies_bouldin_score(T_pca, MM.kmeans(T_pca, k, n_init=10)[0]) for k in ks]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(ks, dbi_z, "-o", color="darkorange", label="K-Means (Z-Score)", linewidth=2)
    ax.plot(ks, dbi_p, "-s", color="teal", label="PCA + K-Means", linewidth=2)
    ax.set_title("Perbandingan Davies-Bouldin Index (WDBC)", fontweight="bold")
    ax.set_xlabel("Jumlah Klaster (K)")
    ax.set_ylabel("Davies-Bouldin Index")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Simulasi DBI WDBC.png", dpi=150)
    plt.close(fig)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
