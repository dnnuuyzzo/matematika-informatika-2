import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

km = importlib.import_module("LIBRARY - (K-Means) Math Library")


def generate_laptop_dataset(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = ["Asus", "Lenovo", "HP", "Acer", "Dell", "MSI", "Apple", "Gigabyte"]
    records = []

    def add_group(prices, models, rams, ssds):
        for p in prices:
            records.append({
                "Nama Laptop": f"{rng.choice(brands)} {rng.choice(models)} {rng.choice(rams)}GB {rng.choice(ssds)}GB",
                "Harga": round(float(p), 3),
            })

    p0 = np.clip(rng.uniform(101.999, 355.0, 203), 101.999, 355.0)
    p1 = np.clip(rng.uniform(365.0, 750.0, 83), 365.0, 750.0)
    p2 = np.array([950.0, 1045.0, 1050.0, 1495.0, 1599.9])
    add_group(p0, ["VivoBook", "IdeaPad", "Pavilion", "Aspire"], [4, 8, 16], [256, 512])
    add_group(p1, ["ZenBook", "ThinkPad", "Envy", "Swift"], [8, 16, 32], [512, 1000])
    add_group(p2, ["ROG Zephyrus", "Legion Pro", "MacBook Pro"], [32, 64], [1000, 2000])
    for _ in range(15):
        records.append({"Nama Laptop": "Unknown Entry", "Harga": np.nan})

    return pd.DataFrame(records).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    print("IMPLEMENTASI PENGELOMPOKAN HARGA LAPTOP (K-MEANS)")
    df = generate_laptop_dataset(42).dropna(subset=["Harga"]).reset_index(drop=True)
    scaler = km.StandardScalerScratch()
    X_scaled = scaler.fit_transform(df[["Harga"]].values)

    ks = list(range(1, 11))
    wcss = [km.KMeansScratch(k=k, random_state=42).fit(X_scaled).wcss_ for k in ks]

    model = km.KMeansScratch(k=3, random_state=42).fit(X_scaled)
    df["raw_c"] = model.labels_
    order = df.groupby("raw_c")["Harga"].mean().sort_values().index.tolist()
    lmap = {old: new for new, old in enumerate(order)}
    cmap = {0: "Harga Rendah", 1: "Harga Menengah", 2: "Harga Tinggi"}
    df["Cluster"] = df["raw_c"].map(lmap)
    df["Kategori"] = df["Cluster"].map(cmap)

    summary = df.groupby(["Cluster", "Kategori"])["Harga"].agg(Jumlah="count", Mean="mean", Min="min", Max="max").reset_index()
    print(summary.to_string(index=False))
    print(f"Silhouette={km.silhouette_score(X_scaled, df['Cluster'].values):.4f} | DBI={km.davies_bouldin_score(X_scaled, df['Cluster'].values):.4f}")

    fig1, ax1 = plt.subplots(figsize=(7.5, 4.8))
    ax1.plot(ks, wcss, marker="o", color="#2B7A9E", linewidth=2)
    ax1.set_title("Elbow Method Dataset Harga Laptop", fontweight="bold")
    ax1.set_xlabel("Jumlah Cluster (k)")
    ax1.set_ylabel("WCSS (Inertia)")
    ax1.set_xticks(ks)
    ax1.grid(True, linestyle="--", alpha=0.35)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (K-Means) Implementasi Elbow Method Laptop.png", dpi=150)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(8.2, 4.8))
    colors = {0: "#440154", 1: "#21918c", 2: "#fde725"}
    for c in sorted(df["Cluster"].unique()):
        sub = df[df["Cluster"] == c]
        ax2.scatter(sub.index, sub["Harga"], c=colors[c], label=f"Cluster {c} ({sub['Kategori'].iloc[0]}, n={len(sub)})", s=45, alpha=0.9)
    ax2.set_title("Hasil Klastering Harga Laptop (k=3)", fontweight="bold")
    ax2.set_xlabel("Indeks Data")
    ax2.set_ylabel("Harga Laptop (Juta Rupiah)")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle="--", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (K-Means) Implementasi Sebaran Klaster Laptop.png", dpi=150)
    plt.close(fig2)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
