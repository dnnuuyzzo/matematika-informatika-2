import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

km = importlib.import_module("LIBRARY - (K-Means) Math Library")


def generate_dataset(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    price = np.concatenate([np.clip(rng.normal(235.83, 60.0, 203), 102.0, 355.0), np.clip(rng.normal(474.36, 95.0, 83), 365.0, 750.0), [950.0, 1040.0, 1050.0, 1500.0, 1599.9]])
    ram = np.concatenate([rng.choice([4, 8], 203), rng.choice([8, 16], 83), rng.choice([16, 32, 64], 5)])
    ssd = np.concatenate([rng.choice([128, 256, 512], 203), rng.choice([256, 512, 1024], 83), rng.choice([1024, 2048], 5)])
    tier = np.array([0] * 203 + [1] * 83 + [2] * 5)
    return pd.DataFrame({"Price": price, "RAM_GB": ram, "SSD_GB": ssd, "Reference_Tier": tier}).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def evaluate(X: np.ndarray, labels: np.ndarray, y_ref: np.ndarray) -> dict:
    mask = labels != -1
    if len(np.unique(labels[mask])) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "ari": 0.0}
    return {
        "silhouette": km.silhouette_score(X[mask], labels[mask]),
        "davies_bouldin": km.davies_bouldin_score(X[mask], labels[mask]),
        "ari": float(adjusted_rand_score(y_ref, labels)),
    }


def save_bar(df: pd.DataFrame, x_col: str, y_col: str, title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    vals = df[y_col].fillna(0.0)
    bars = ax.bar(df[x_col].astype(str), vals, color="#3b6ea5", edgecolor="#1e3c5a")
    for bar, val in zip(bars, df[y_col]):
        if pd.notna(val):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(y_col.capitalize())
    ax.tick_params(axis="x", rotation=18, labelsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / f"VISUALISASI - (K-Means) {fname}", dpi=160)
    plt.close(fig)


def main() -> None:
    df_base = generate_dataset(42)
    rng = np.random.default_rng(42)
    df_out = pd.concat([df_base, pd.DataFrame({"Price": rng.uniform(1800, 3500, 10), "RAM_GB": rng.choice([32, 64], 10), "SSD_GB": rng.choice([1024, 2048], 10), "Reference_Tier": [2] * 10})], ignore_index=True)
    y_ref = df_base["Reference_Tier"].values
    X_price = km.StandardScalerScratch().fit_transform(df_base[["Price"]].values)

    # Exp 1: Hyperparameters
    rows1 = []
    for k in range(2, 10):
        for init in ["kmeans++", "random"]:
            m = km.KMeansScratch(k=k, init=init, random_state=42).fit(X_price)
            rows1.append({"k": k, "init": init, "inertia_wcss": m.wcss_, **evaluate(X_price, m.labels_, y_ref)})
    df1 = pd.DataFrame(rows1)
    df1.to_csv(OUT_DIR / "DATA - (K-Means) Eksperimen Hyperparameter.csv", index=False)
    sub1 = df1[df1["init"] == "kmeans++"]
    for col, title, color, fname in [
        ("inertia_wcss", "Elbow Method (WCSS / Inertia)", "#2b5c8f", "Eksperimen 1 Elbow WCSS.png"),
        ("silhouette", "Silhouette Score vs Jumlah Klaster", "#2f8f5b", "Eksperimen 1 Silhouette Score.png"),
        ("davies_bouldin", "Davies-Bouldin Index vs Jumlah Klaster", "#c2593f", "Eksperimen 1 Davies Bouldin Index.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.plot(sub1["k"], sub1[col], marker="o", color=color, linewidth=2)
        ax.axvline(3, linestyle="--", color="red", alpha=0.6, label="k=3")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Jumlah Klaster (k)")
        ax.set_ylabel(col)
        ax.legend()
        ax.grid(True, linestyle=":", alpha=0.6)
        fig.tight_layout()
        fig.savefig(VIS_DIR / f"VISUALISASI - (K-Means) {fname}", dpi=160)
        plt.close(fig)

    # Exp 2: Algorithm Comparison
    algos = {
        "K-Means (Scratch)": km.KMeansScratch(k=3, random_state=42).fit_predict(X_price),
        "Agglomerative (Ward)": AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X_price),
        "GMM (k=3)": GaussianMixture(n_components=3, random_state=42).fit_predict(X_price),
        "DBSCAN": DBSCAN(eps=0.5, min_samples=5).fit_predict(X_price),
    }
    df2 = pd.DataFrame([{"algorithm": n, **evaluate(X_price, lbl, y_ref)} for n, lbl in algos.items()])
    df2.to_csv(OUT_DIR / "DATA - (K-Means) Eksperimen Perbandingan Algoritma.csv", index=False)
    save_bar(df2, "algorithm", "silhouette", "Perbandingan Silhouette Score Antar Algoritma", "Eksperimen 2 Perbandingan Algoritma.png")

    # Exp 3: Scaling Ablation
    X_raw = df_base[["Price", "RAM_GB", "SSD_GB"]].values.astype(float)
    scalers = {"Raw": X_raw, "StandardScaler": StandardScaler().fit_transform(X_raw), "MinMaxScaler": MinMaxScaler().fit_transform(X_raw), "RobustScaler": RobustScaler().fit_transform(X_raw)}
    df3 = pd.DataFrame([{"preprocessing": n, **evaluate(Xt, km.KMeansScratch(k=3).fit_predict(Xt), y_ref)} for n, Xt in scalers.items()])
    df3.to_csv(OUT_DIR / "DATA - (K-Means) Eksperimen Ablasi Scaling.csv", index=False)
    save_bar(df3, "preprocessing", "silhouette", "Pengaruh Metode Scaling terhadap Silhouette Score", "Eksperimen 3 Ablasi Scaling.png")

    # Exp 4: Feature Variation
    fsets = {"Price (1D)": ["Price"], "Price+RAM (2D)": ["Price", "RAM_GB"], "Price+SSD (2D)": ["Price", "SSD_GB"], "Price+RAM+SSD (3D)": ["Price", "RAM_GB", "SSD_GB"]}
    df4 = pd.DataFrame([{"feature_set": n, **evaluate(StandardScaler().fit_transform(df_base[cols]), km.KMeansScratch(k=3).fit_predict(StandardScaler().fit_transform(df_base[cols])), y_ref)} for n, cols in fsets.items()])
    df4.to_csv(OUT_DIR / "DATA - (K-Means) Eksperimen Variasi Fitur.csv", index=False)
    save_bar(df4, "feature_set", "silhouette", "Pengaruh Kombinasi Fitur terhadap Silhouette Score", "Eksperimen 4 Variasi Fitur.png")

    # Exp 5: Outlier Robustness
    X_std_o = StandardScaler().fit_transform(df_out[["Price"]].values)
    X_rob_o = RobustScaler().fit_transform(df_out[["Price"]].values)
    y_o = df_out["Reference_Tier"].values
    df5 = pd.DataFrame([
        {"model": "K-Means + StandardScaler", **evaluate(X_std_o, km.KMeansScratch(k=3).fit_predict(X_std_o), y_o)},
        {"model": "K-Means + RobustScaler", **evaluate(X_rob_o, km.KMeansScratch(k=3).fit_predict(X_rob_o), y_o)},
        {"model": "GMM + StandardScaler", **evaluate(X_std_o, GaussianMixture(n_components=3, random_state=42).fit_predict(X_std_o), y_o)},
    ])
    df5.to_csv(OUT_DIR / "DATA - (K-Means) Eksperimen Ketahanan Outlier.csv", index=False)
    save_bar(df5, "model", "silhouette", "Ketahanan Model terhadap Outlier Ekstrem", "Eksperimen 5 Ketahanan Outlier.png")
    print("Seluruh eksperimen K-Means selesai. Output & visualisasi tersimpan.")


if __name__ == "__main__":
    main()
