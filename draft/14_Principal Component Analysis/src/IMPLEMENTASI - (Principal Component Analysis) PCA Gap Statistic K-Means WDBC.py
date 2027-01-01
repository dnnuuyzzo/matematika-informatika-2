import importlib
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

pca_lib = importlib.import_module("LIBRARY - (Principal Component Analysis) Math Library")
MM = pca_lib.MatrixMath
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")


def main() -> None:
    print("IMPLEMENTASI PCA, GAP STATISTIC, DAN K-MEANS PADA DATASET WDBC")
    df_raw, _ = pca_lib.load_wdbc()
    df_win = pd.DataFrame(MM.winsorize_iqr(df_raw.values), columns=df_raw.columns)
    X_scaled, _, _ = MM.zscore(df_win.values)
    df_scaled = pd.DataFrame(X_scaled, columns=df_raw.columns)

    corr_matrix = MM.correlation_matrix(df_scaled.values)
    upper = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    print(f"Pasangan fitur dengan |r| > 0.8: {int((np.abs(corr_matrix[upper]) > 0.8).sum())}")

    evals, _ = MM.eigendecomposition(df_scaled.values)
    n_comp = max(1, int(np.sum(evals > 1.0)))
    transformed, _, _, evr = MM.pca_transform(df_scaled.values, n_comp)
    df_pca = pd.DataFrame(transformed, columns=[f"PC{i+1}" for i in range(n_comp)])
    print(f"Komponen terpilih (Eigenvalue > 1): {n_comp} | Varians Kumulatif: {np.sum(evr[:n_comp]) * 100:.2f}%")

    _, gaps, sks, opt_k = MM.gap_statistic(df_pca.values, k_range=range(1, 11), n_refs=15, random_state=42)
    print(f"K Optimal (Gap Statistic, 1-SE): {opt_k}")

    k_vals = list(range(2, 9))
    dbi_km = {k: MM.davies_bouldin_score(df_scaled.values, MM.kmeans(df_scaled.values, k, n_init=20)[0]) for k in k_vals}
    dbi_pca = {}
    opt_labels = None
    for k in k_vals:
        labs, _, _ = MM.kmeans(df_pca.values, k, n_init=20)
        dbi_pca[k] = MM.davies_bouldin_score(df_pca.values, labs)
        if k == opt_k:
            opt_labels = labs

    comp_df = pd.DataFrame({"K": k_vals, "DBI_KMeans": [round(dbi_km[k], 5) for k in k_vals], "DBI_PCA_KMeans": [round(dbi_pca[k], 5) for k in k_vals]})
    print("\nEvaluasi Davies-Bouldin Index (K=2..8):\n", comp_df.to_string(index=False))

    # Separate visualizations
    for df_box, title, fname in [
        (df_raw, "Distribusi Fitur Sebelum Winsorizing", "Boxplot Fitur Sebelum Winsorizing.png"),
        (df_win, "Distribusi Fitur Sesudah Winsorizing (IQR 1.5x)", "Boxplot Fitur Sesudah Winsorizing.png"),
    ]:
        fig, ax = plt.subplots(figsize=(11, 5.2))
        df_box.boxplot(ax=ax, rot=90)
        ax.set_title(title, fontweight="bold")
        ax.tick_params(axis="x", labelsize=7)
        fig.tight_layout()
        fig.savefig(VIS_DIR / f"VISUALISASI - (Principal Component Analysis) {fname}", dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(pd.DataFrame(corr_matrix, index=df_scaled.columns, columns=df_scaled.columns),
                cmap="RdBu_r", center=0, square=True, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Matriks Korelasi Pearson Fitur WDBC", fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Heatmap Korelasi Fitur.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(range(1, len(evals) + 1), evals, "o-", color="steelblue", linewidth=2)
    ax.axhline(1.0, color="red", linestyle="--", label="Kaiser Criterion (Eigenvalue = 1)")
    ax.set_title("Scree Plot Eigenvalue PCA (WDBC)", fontweight="bold")
    ax.set_xlabel("Komponen Utama")
    ax.set_ylabel("Eigenvalue")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Scree Plot Eigenvalue WDBC.png", dpi=160)
    plt.close(fig)

    cum_var = np.cumsum(evals) / evals.sum() * 100.0
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(range(1, len(cum_var) + 1), cum_var, "s-", color="darkgreen", linewidth=2)
    ax.axhline(90.0, color="orange", linestyle="--", label="Batas 90%")
    ax.axvline(n_comp, color="red", linestyle="--", label=f"Terpilih: {n_comp} PC")
    ax.set_title("Cumulative Explained Variance PCA (WDBC)", fontweight="bold")
    ax.set_xlabel("Jumlah Komponen Utama")
    ax.set_ylabel("Varians Kumulatif (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Cumulative Variance WDBC.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar(range(1, len(gaps) + 1), gaps, yerr=sks, fmt="-o", color="teal", capsize=5, linewidth=2, label="Gap ± SE")
    ax.axvline(opt_k, color="red", linestyle="--", label=f"Optimal K = {opt_k}")
    ax.set_title("Gap Statistic untuk Penentuan K Optimal (WDBC)", fontweight="bold")
    ax.set_xlabel("Jumlah Klaster (K)")
    ax.set_ylabel("Gap Statistic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Gap Statistic WDBC.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(k_vals, [dbi_km[k] for k in k_vals], "-o", color="darkorange", linewidth=2, label="K-Means (Z-Score)")
    ax.plot(k_vals, [dbi_pca[k] for k in k_vals], "-s", color="teal", linewidth=2, label="PCA + K-Means")
    ax.axvline(opt_k, color="red", linestyle="--", label=f"Optimal K = {opt_k}")
    ax.set_title("Perbandingan Davies-Bouldin Index (K-Means vs PCA+K-Means)", fontweight="bold")
    ax.set_xlabel("Jumlah Klaster (K)")
    ax.set_ylabel("Davies-Bouldin Index")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Perbandingan DBI WDBC.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(df_pca["PC1"], df_pca["PC2"], c=opt_labels, cmap="viridis", s=50, alpha=0.85, edgecolor="k", linewidth=0.3)
    fig.colorbar(sc, ax=ax, label="Cluster")
    ax.set_title(f"Sebaran Klaster pada Ruang PCA (K = {opt_k})", fontweight="bold")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Sebaran Klaster PCA.png", dpi=160)
    plt.close(fig)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
