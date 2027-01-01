import importlib
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, BisectingKMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture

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
    df, y = pca_lib.load_wdbc()
    X_raw = df.values
    X_win = MM.winsorize_iqr(X_raw)
    X_z_raw, _, _ = MM.zscore(X_raw)
    X_z_win, _, _ = MM.zscore(X_win)
    T_pca, _, _, _ = MM.pca_transform(X_z_win, 6)

    # Exp 1: Ablation
    conds = {"Raw + Z-Score": X_z_raw, "Winsorized + Z-Score": X_z_win, "Winsorized + PCA (6 PC)": T_pca}
    res1 = []
    for name, data in conds.items():
        labs, _, _ = MM.kmeans(data, k=2, n_init=20)
        res1.append({"Pipeline": name, "DBI": MM.davies_bouldin_score(data, labs), "Silhouette": MM.silhouette_score(data, labs), "ARI": adjusted_rand_score(y, labs), "NMI": normalized_mutual_info_score(y, labs)})
    df1 = pd.DataFrame(res1)
    print("[EKSPERIMEN 1] Ablasi:\n", df1.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    xi, w = np.arange(len(df1)), 0.22
    ax.bar(xi - w, df1["DBI"], w, label="DBI (↓)", color="crimson")
    ax.bar(xi, df1["Silhouette"], w, label="Silhouette (↑)", color="teal")
    ax.bar(xi + w, df1["ARI"], w, label="ARI (↑)", color="darkorange")
    ax.set_xticks(xi, df1["Pipeline"])
    ax.set_title("Eksperimen 1: Studi Ablasi Preprocessing dan PCA", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Eksperimen 1 Ablasi.png", dpi=160)
    plt.close(fig)

    # Exp 2: Sensitivity to number of PCs (2 separate PNGs)
    n_range = list(range(1, 15))
    ari_l, sil_l, var_l = [], [], []
    for n in n_range:
        T, _, _, evr = MM.pca_transform(X_z_win, n)
        labs, _, _ = MM.kmeans(T, k=2, n_init=20)
        ari_l.append(adjusted_rand_score(y, labs))
        sil_l.append(MM.silhouette_score(T, labs))
        var_l.append(float(np.sum(evr[:n]) * 100.0))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(n_range, ari_l, "-o", color="darkcyan", linewidth=2, label="ARI")
    ax.plot(n_range, sil_l, "-s", color="darkorange", linewidth=2, label="Silhouette")
    ax.set_title("Eksperimen 2: Kualitas Klaster vs Jumlah Komponen PCA", fontweight="bold")
    ax.set_xlabel("Jumlah Komponen Utama (PC)")
    ax.set_ylabel("Skor Evaluasi")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Eksperimen 2 Kualitas Klaster PCA.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(n_range, var_l, "-^", color="purple", linewidth=2)
    ax.axhline(90, color="red", linestyle="--", label="Batas 90%")
    ax.set_title("Eksperimen 2: Varians Kumulatif vs Jumlah Komponen PCA", fontweight="bold")
    ax.set_xlabel("Jumlah Komponen Utama (PC)")
    ax.set_ylabel("Explained Variance (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Eksperimen 2 Varians Kumulatif PCA.png", dpi=160)
    plt.close(fig)

    # Exp 3: Algorithm comparison
    algos = {
        "K-Means (Custom)": MM.kmeans(T_pca, k=2, n_init=20)[0],
        "Agglomerative": AgglomerativeClustering(n_clusters=2, linkage="ward").fit(T_pca).labels_,
        "Bisecting K-Means": BisectingKMeans(n_clusters=2, random_state=42).fit(T_pca).labels_,
        "Gaussian Mixture": GaussianMixture(n_components=2, random_state=42).fit_predict(T_pca),
    }
    res3 = [{"Algorithm": name, "DBI": MM.davies_bouldin_score(T_pca, labs), "Silhouette": MM.silhouette_score(T_pca, labs), "ARI": adjusted_rand_score(y, labs)} for name, labs in algos.items()]
    df3 = pd.DataFrame(res3)
    print("\n[EKSPERIMEN 3] Perbandingan Algoritma:\n", df3.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    xi3, w3 = np.arange(len(df3)), 0.25
    ax.bar(xi3 - w3, df3["DBI"], w3, label="DBI (↓)", color="crimson")
    ax.bar(xi3, df3["Silhouette"], w3, label="Silhouette (↑)", color="teal")
    ax.bar(xi3 + w3, df3["ARI"], w3, label="ARI (↑)", color="darkorange")
    ax.set_xticks(xi3, df3["Algorithm"])
    ax.set_title("Eksperimen 3: Perbandingan Algoritma Klastering pada Ruang PCA", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Eksperimen 3 Perbandingan Algoritma.png", dpi=160)
    plt.close(fig)

    # Exp 4: Optimal K methods (4 separate PNGs)
    k_range = list(range(1, 11))
    _, gaps, sks, gap_k = MM.gap_statistic(T_pca, k_range=k_range, n_refs=12)
    inertias, dbis, sils = [], [], []
    for k in k_range:
        labs, _, inertia = MM.kmeans(T_pca, k, n_init=15)
        inertias.append(inertia)
        dbis.append(MM.davies_bouldin_score(T_pca, labs))
        sils.append(MM.silhouette_score(T_pca, labs) if k >= 2 else 0.0)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.errorbar(k_range, gaps, yerr=sks, fmt="-o", color="teal", capsize=4, linewidth=2)
    ax.axvline(gap_k, color="red", linestyle="--", label=f"Optimal K={gap_k}")
    ax.set_title("Eksperimen 4: Penentuan K Optimal (Gap Statistic)", fontweight="bold")
    ax.set_xlabel("Jumlah Klaster (K)")
    ax.set_ylabel("Gap Statistic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Principal Component Analysis) Eksperimen 4 Gap Statistic.png", dpi=160)
    plt.close(fig)

    for vals, title, ylabel, color, fname, vline_k in [
        (inertias, "Eksperimen 4: Metode Elbow (Inertia WCSS)", "Inertia", "darkorange", "Eksperimen 4 Elbow Inertia.png", None),
        (sils[1:], "Eksperimen 4: Silhouette Score (K=2..10)", "Silhouette Score", "royalblue", "Eksperimen 4 Silhouette Score.png", range(2, 11)[int(np.argmax(sils[1:]))]),
        (dbis[1:], "Eksperimen 4: Davies-Bouldin Index (K=2..10)", "DBI", "crimson", "Eksperimen 4 Davies Bouldin Index.png", range(2, 11)[int(np.argmin(dbis[1:]))]),
    ]:
        xs = k_range if vline_k is None else list(range(2, 11))
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.plot(xs, vals, "-o", color=color, linewidth=2)
        if vline_k is not None:
            ax.axvline(vline_k, color="red", linestyle="--", label=f"Optimal K={vline_k}")
            ax.legend()
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Jumlah Klaster (K)")
        ax.set_ylabel(ylabel)
        fig.tight_layout()
        fig.savefig(VIS_DIR / f"VISUALISASI - (Principal Component Analysis) {fname}", dpi=160)
        plt.close(fig)

    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
