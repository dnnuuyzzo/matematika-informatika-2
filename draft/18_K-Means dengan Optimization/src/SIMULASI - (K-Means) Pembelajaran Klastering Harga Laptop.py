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

km = importlib.import_module("LIBRARY - (K-Means) Math Library")


def generate_laptop_prices(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low = np.clip(rng.normal(235.83, 55.0, 203), 101.999, 355.0)
    mid = np.clip(rng.normal(474.36, 95.0, 83), 365.0, 750.0)
    high = np.array([950.0, 1040.0, 1050.0, 1500.0, 1599.9])
    prices = np.concatenate([low, mid, high])
    rng.shuffle(prices)
    return prices.reshape(-1, 1)


def main() -> None:
    print("SIMULASI PEMBELAJARAN K-MEANS HARGA LAPTOP")
    print(f"Jarak 2D contoh: {km.euclidean_distance([300.0, 16.0], [250.0, 8.0]):.2f}")

    X = generate_laptop_prices(seed=42)
    scaler = km.StandardScalerScratch()
    X_scaled = scaler.fit_transform(X)

    ks = list(range(1, 11))
    wcss_vals = [km.KMeansScratch(k=k, random_state=42).fit(X_scaled).wcss_ for k in ks]

    model = km.KMeansScratch(k=3, random_state=42).fit(X_scaled)
    centroids_orig = scaler.inverse_transform(model.centroids).flatten()
    order = np.argsort(centroids_orig)
    label_map = {old: new for new, old in enumerate(order)}
    sorted_labels = np.array([label_map[lbl] for lbl in model.labels_])

    kategori = {0: "Harga Rendah", 1: "Harga Menengah", 2: "Harga Tinggi"}
    for c_idx in range(3):
        vals = X[sorted_labels == c_idx].flatten()
        print(f"  Cluster {c_idx} ({kategori[c_idx]}): n={len(vals)}, Mean={np.mean(vals):.2f}")

    fig1, ax1 = plt.subplots(figsize=(7.5, 4.8))
    ax1.plot(ks, wcss_vals, marker="o", linewidth=2, color="#2b6cb0")
    ax1.axvline(3, color="red", linestyle="--", label="Titik Siku (k=3)")
    ax1.set_title("Elbow Method Berdasarkan Harga Laptop (Simulasi)", fontweight="bold")
    ax1.set_xlabel("Jumlah Cluster (k)")
    ax1.set_ylabel("WCSS (Inertia)")
    ax1.set_xticks(ks)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (K-Means) Simulasi Elbow Method.png", dpi=160)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(8, 4.8))
    colors = {0: "#440154", 1: "#21918c", 2: "#fde725"}
    idx = np.arange(len(X))
    for c_idx in range(3):
        m = sorted_labels == c_idx
        ax2.scatter(idx[m], X[m].flatten(), c=colors[c_idx], label=f"Cluster {c_idx} ({kategori[c_idx]})", alpha=0.85, edgecolors="k", linewidths=0.3)
    ax2.set_title("Hasil Klastering Harga Laptop (Simulasi k=3)", fontweight="bold")
    ax2.set_xlabel("Indeks Data")
    ax2.set_ylabel("Harga Laptop (Juta Rupiah)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (K-Means) Simulasi Hasil Klastering.png", dpi=160)
    plt.close(fig2)

    X_out = np.vstack([X, [[5000.0]]])
    s_out = km.StandardScalerScratch()
    km_out = km.KMeansScratch(k=3, random_state=42).fit(s_out.fit_transform(X_out))
    print(f"Sensitivitas outlier (5000 jt) -> Centroid={np.round(np.sort(s_out.inverse_transform(km_out.centroids).flatten()), 2)}")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
