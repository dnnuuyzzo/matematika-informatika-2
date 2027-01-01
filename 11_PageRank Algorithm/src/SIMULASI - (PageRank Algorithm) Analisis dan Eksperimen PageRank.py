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

math_lib = importlib.import_module("LIBRARY - (PageRank Algorithm) Math Library")


def plot_konvergensi_skor(hist, labels, path):
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    iters = range(hist.shape[0])
    colors = ["#2563EB", "#16A34A", "#DC2626"]
    for idx, lbl in enumerate(labels):
        ax.plot(iters, hist[:, idx], "o-", color=colors[idx], lw=2, markersize=4, label=lbl)
    ax.set_xlabel("Iterasi (k)")
    ax.set_ylabel("Skor PageRank")
    ax.set_title("Konvergensi Skor PageRank per Iterasi (d = 0.85)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivitas_damping(adj, path):
    d_values = [0.5, 0.7, 0.85, 0.9, 0.95]
    iters_needed = []
    for d in d_values:
        _, it, _ = math_lib.pagerank_flexible(adj, damping=d, tol=1e-8, max_iter=300)
        iters_needed.append(it)

    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=150)
    bars = ax.bar([str(d) for d in d_values], iters_needed, color="#7C3AED", edgecolor="#4C1D95")
    for bar, val in zip(bars, iters_needed):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(iters_needed) * 1.18)
    ax.set_xlabel("Damping Factor (d)")
    ax.set_ylabel("Jumlah Iterasi Konvergen")
    ax.set_title("Sensitivitas Damping Factor terhadap Kecepatan Konvergensi", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_perbandingan_metode(labels, pr_scores, hits_scores, deg_scores, path):
    idx = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    ax.bar(idx - w, pr_scores, w, label="PageRank", color="#2563EB")
    ax.bar(idx, hits_scores, w, label="HITS Authority", color="#10B981")
    ax.bar(idx + w, deg_scores, w, label="In-Degree", color="#F59E0B")
    ax.set_xticks(idx)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Skor Ternormalisasi")
    ax.set_title("Perbandingan Peringkat Node: PageRank vs HITS vs In-Degree", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_residual_log(residuals, path):
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=150)
    ax.semilogy(range(1, len(residuals) + 1), [max(r, 1e-16) for r in residuals], "o-", color="#DC2626", lw=2)
    ax.set_xlabel("Iterasi (k)")
    ax.set_ylabel("Residual L1 (Skala Log)")
    ax.set_title("Penurunan Residual L1 Power Iteration PageRank", fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    labels = ["P1", "P2", "P3"]
    A = np.array([[0, 1, 0], [1, 0, 1], [1, 0, 0]], dtype=float)
    S = math_lib.build_stochastic_matrix(A)
    G = math_lib.build_google_matrix(S, damping=0.85)
    pr_scores, iters, residuals, hist = math_lib.power_iteration(G, max_iter=50, tol=1e-7)

    hits_scores = math_lib.hits_authority(A)
    deg_scores = math_lib.in_degree_centrality(A)

    plot_konvergensi_skor(hist, labels, VIS_DIR / "VISUALISASI - (PageRank Algorithm) Konvergensi Skor PageRank.png")
    plot_residual_log(residuals, VIS_DIR / "VISUALISASI - (PageRank Algorithm) Penurunan Residual L1.png")
    plot_sensitivitas_damping(A, VIS_DIR / "VISUALISASI - (PageRank Algorithm) Sensitivitas Damping Factor.png")
    plot_perbandingan_metode(labels, pr_scores, hits_scores, deg_scores, VIS_DIR / "VISUALISASI - (PageRank Algorithm) Perbandingan PageRank HITS InDegree.png")

    csv_path = OUT_DIR / "DATA - (PageRank Algorithm) Hasil Peringkat Node.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Node", "PageRank", "HITS Authority", "In-Degree"])
        for lbl, pr, ht, dg in zip(labels, pr_scores, hits_scores, deg_scores):
            writer.writerow([lbl, f"{pr:.6f}", f"{ht:.6f}", f"{dg:.6f}"])

    print("SIMULASI ALGORITMA PAGERANK")
    print(f"Konvergen dalam {iters} iterasi | Skor={[round(float(x), 4) for x in pr_scores]}")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
