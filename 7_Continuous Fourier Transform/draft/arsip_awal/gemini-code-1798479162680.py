from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_scaling_and_memory(sizes: list[int], fft_ms: list[float], dft_ms: list[float], mem_mb: dict[str, float], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(sizes, dft_ms, marker="o", label="DFT (O(N^2))")
    ax1.plot(sizes, fft_ms, marker="s", label="FFT (O(N log N))")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Ukuran Sinyal (N)")
    ax1.set_ylabel("Waktu Eksekusi (ms)")
    ax1.set_title("Komparasi Skalabilitas Waktu")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    names = list(mem_mb.keys())
    vals = [mem_mb[k] for k in names]
    ax2.bar(names, vals)
    ax2.set_ylabel("Peak Memory (MB)")
    ax2.set_title("Komparasi Memori (Non-MRI)")
    ax2.tick_params(axis="x", rotation=25)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "exp1_scaling_memory.png", dpi=150)
    plt.close(fig)


def plot_ablation_topk(rows: list[dict], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    ks = [r["top_k"] for r in rows]
    snrs = [r["snr_db"] for r in rows]

    plt.figure(figsize=(7, 4))
    plt.plot(ks, snrs, marker="^")
    plt.xscale("log")
    plt.xlabel("Top-K Komponen Frekuensi (SFT)")
    plt.ylabel("SNR (dB)")
    plt.title("Ablation Study: Pengaruh Top-K terhadap Kualitas Rekonstruksi")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "exp3_ablation_sft_topk.png", dpi=150)
    plt.close()


def plot_stft_ablation(rows: list[dict], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"{r['window']}\n({r['nperseg']}/{r['noverlap']})" for r in rows]
    mses = [r["mse"] for r in rows]

    plt.figure(figsize=(8, 4))
    plt.bar(labels, mses)
    plt.ylabel("MSE Rekonstruksi Chirp")
    plt.title("Ablation Study: Window & Overlap pada STFT")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "exp4_ablation_stft_window.png", dpi=150)
    plt.close()