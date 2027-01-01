import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
ASSETS_DIR = BASE_DIR / "assets"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

svd_lib = importlib.import_module("LIBRARY - (Singular Value Decomposition) Math Library")


def main() -> None:
    img_path = ASSETS_DIR / "GAMBAR - (Singular Value Decomposition) Dog Original.jpg"
    img_gray, orig_size = svd_lib.load_image_grayscale(str(img_path))
    print(f"KOMPRESI CITRA SVD | Dimensi={img_gray.shape} | Ukuran Asli={orig_size}")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(img_gray, cmap="gray", vmin=0, vmax=255)
    ax.set_title("Citra Grayscale Asli", fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Singular Value Decomposition) Citra Asli Grayscale.png", dpi=150)
    plt.close(fig)

    s_all = None
    for k in [5, 20, 50, 100]:
        comp, info = svd_lib.compress_image_svd(img_gray, k)
        s_all = info["singular_values_all"]
        print(f"  Rank k={k:3d} | Rasio={info['compression_ratio']:.3f} | Hemat={info['storage_savings_percent']:.1f}% | RelErr={info['relative_error']:.4f}")
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        ax.imshow(comp, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Hasil Kompresi SVD (Rank k={k}, Hemat={info['storage_savings_percent']:.1f}%)", fontweight="bold")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(VIS_DIR / f"VISUALISASI - (Singular Value Decomposition) Kompresi Citra Rank {k}.png", dpi=150)
        plt.close(fig)

    cum_energy = svd_lib.energy_cumulative(s_all)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(np.arange(1, len(cum_energy) + 1), cum_energy, color="#1f77b4", linewidth=2)
    for target in [90.0, 95.0, 99.0]:
        k_req = min(int(np.searchsorted(cum_energy, target) + 1), len(cum_energy))
        ax.axhline(target, color="red", linestyle="--", alpha=0.5, linewidth=1)
        ax.annotate(f"k={k_req} ({target:.0f}%)", (k_req, target), xytext=(6, -10), textcoords="offset points", fontsize=8.5)
    ax.set_title("Energi Kumulatif Nilai Singular Citra", fontweight="bold")
    ax.set_xlabel("Rank k")
    ax.set_ylabel("Energi Kumulatif (%)")
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Singular Value Decomposition) Energi Kumulatif Citra.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.semilogy(np.arange(1, len(s_all) + 1), s_all, color="#d62728", linewidth=1.8)
    ax.set_title("Spektrum Nilai Singular Citra (Skala Logaritmik)", fontweight="bold")
    ax.set_xlabel("Indeks Nilai Singular")
    ax.set_ylabel("Nilai Singular (log)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Singular Value Decomposition) Spektrum Nilai Singular Citra.png", dpi=150)
    plt.close(fig)
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
