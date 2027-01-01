from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from experiments.dft_core import fft_spectrum, preprocess_signal


def plot_spectra_grid(dataset: dict[str, tuple[int, np.ndarray]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(dataset)
    fig, axes = plt.subplots(n, 1, figsize=(9, 2.4 * max(1, n)), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, (name, (sr, sig)) in zip(axes, dataset.items()):
        x = preprocess_signal(sig, dc_removal=True, pre_emphasis=0.0)
        freqs, mag = fft_spectrum(x, sr, n_fft=8192)
        mask = freqs <= 1500
        ax.plot(freqs[mask], mag[mask] / (np.max(mag[mask]) + 1e-12))
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Frekuensi (Hz) — DFT Tanpa Window")
    fig.suptitle("Spektrum Vokal Asli (Normalisasi)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_complexity_benchmark(bench: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ns = [r["N"] for r in bench]
    dft_ms = [r["dft_ms"] for r in bench]
    fft_ms = [r["fft_ms"] for r in bench]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ns, dft_ms, marker="o", label="Direct DFT O(N^2)")
    ax.plot(ns, fft_ms, marker="s", label="Radix FFT O(N log N)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Panjang Sampel N")
    ax.set_ylabel("Waktu Eksekusi (ms, log)")
    ax.set_title("Perbandingan Komputasi DFT vs FFT")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_similarity_heatmap(labels: list[str], matrix: list[list[float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(matrix)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(arr, vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{arr[i, j]:.2f}", ha="center", va="center", color="white" if arr[i, j] < 0.6 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Cosine Similarity")
    ax.set_title("Kemiripan Spektral Antar-Vokal (Bin DFT)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)