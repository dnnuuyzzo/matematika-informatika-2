from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_hyperparameter_sweep(n_vals: list[int], snr_none: list[float], snr_lanczos: list[float], out_path: Path) -> None:
    plt.figure(figsize=(8, 4.5))
    plt.plot(n_vals, snr_none, marker="o", label="Fourier Truncated (No Window)")
    plt.plot(n_vals, snr_lanczos, marker="s", label="Fourier + Lanczos Sigma")
    plt.xlabel("Jumlah Harmonik (N)")
    plt.ylabel("SNR (dB)")
    plt.title("Exp 1: Pengaruh Jumlah Harmonik & Windowing (Sawtooth)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_algorithm_comparison(
    t: np.ndarray,
    target: np.ndarray,
    preds: dict[str, np.ndarray],
    out_path: Path,
    n_show: int = 300,
) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(t[:n_show] * 1e3, target[:n_show], label="Target p(t)", linewidth=2.0, color="black")
    for name, q in preds.items():
        plt.plot(t[:n_show] * 1e3, q[:n_show], linestyle="--", label=name, alpha=0.9)
    plt.xlabel("Waktu (ms)")
    plt.ylabel("Amplitudo")
    plt.title("Exp 2: Perbandingan Algoritma Hampiran (Cuplikan Gelombang)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_ablation_bar(rows: list[dict[str, float | str]], out_path: Path) -> None:
    labels = [str(r["variant"]) for r in rows]
    rmses = [float(r["rmse"]) for r in rows]

    plt.figure(figsize=(9, 4.5))
    plt.barh(labels, rmses)
    plt.xlabel("RMSE (lebih rendah = lebih akurat)")
    plt.title("Exp 4: Ablation Study Komponen Model")
    plt.gca().invert_yaxis()
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()