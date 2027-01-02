from __future__ import annotations
from pathlib import Path
import numpy as np

from .ablation import run_ablation_study
from .approximators import reconstruct_fft_bandlimited, reconstruct_fourier, reconstruct_sparse_top_k
from .metrics import evaluate_reconstruction
from .signals import generate_dataset
from .visualization import plot_ablation_bar, plot_algorithm_comparison, plot_hyperparameter_sweep


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    fs = 100_000.0
    f0 = 1_000.0
    dataset = generate_dataset(fs=fs, duration=0.004, f0=f0)

    # --- Eksperimen 1: Hyperparameter Sweep (N harmonik & Lanczos sigma) ---
    saw = dataset["sawtooth"]
    n_vals = [1, 3, 5, 10, 15, 20, 30]
    snr_none, snr_lanczos = [], []
    for n in n_vals:
        q_none = reconstruct_fourier(saw.values, saw.time, f0=f0, fs=fs, n_harmonics=n, window_mode="none")
        q_lanc = reconstruct_fourier(saw.values, saw.time, f0=f0, fs=fs, n_harmonics=n, window_mode="lanczos")
        snr_none.append(evaluate_reconstruction(saw.values, q_none, fs)["snr_db"])
        snr_lanczos.append(evaluate_reconstruction(saw.values, q_lanc, fs)["snr_db"])
    plot_hyperparameter_sweep(n_vals, snr_none, snr_lanczos, out_dir / "exp1_hyperparam_sweep.png")

    # --- Eksperimen 2: Perbandingan Algoritma ---
    preds = {
        "Fourier N=15": reconstruct_fourier(saw.values, saw.time, f0=f0, fs=fs, n_harmonics=15),
        "Lanczos N=15": reconstruct_fourier(saw.values, saw.time, f0=f0, fs=fs, n_harmonics=15, window_mode="lanczos"),
        "Sparse Top-5": reconstruct_sparse_top_k(saw.values, saw.time, f0=f0, fs=fs, top_k=5),
        "FFT Bandlimited": reconstruct_fft_bandlimited(saw.values, fs=fs),
    }
    print("=== EXP 2: PERBANDINGAN ALGORITMA (SAWTOOTH) ===")
    for name, q in preds.items():
        m = evaluate_reconstruction(saw.values, q, fs)
        print(f"{name:18s} | RMSE={m['rmse']:.4f} | SNR={m['snr_db']:.2f} dB | LSD={m['lsd_db']:.2f} dB")
    plot_algorithm_comparison(saw.time, saw.values, preds, out_dir / "exp2_algo_comparison.png")

    # --- Eksperimen 3: Variasi Dataset ---
    print("\n=== EXP 3: VARIASI DATASET (FOURIER N=15) ===")
    for name, spec in dataset.items():
        q = reconstruct_fourier(spec.values, spec.time, f0=spec.f0, fs=spec.fs, n_harmonics=15)
        m = evaluate_reconstruction(spec.values, q, spec.fs)
        print(f"{name:18s} | RMSE={m['rmse']:.4f} | SNR={m['snr_db']:.2f} dB | BandRatio={m['band_energy_ratio']:.3f}")

    # --- Eksperimen 4: Ablation Study ---
    print("\n=== EXP 4: ABLATION STUDY (NOISY SAWTOOTH) ===")
    noisy = dataset["noisy_sawtooth"]
    ab_rows = run_ablation_study(noisy.values, noisy.time, f0=noisy.f0, fs=noisy.fs, n_harmonics=15)
    for row in ab_rows:
        print(f"{str(row['variant']):22s} | RMSE={row['rmse']:.4f} | SNR={row['snr_db']:.2f} dB")
    plot_ablation_bar(ab_rows, out_dir / "exp4_ablation.png")


if __name__ == "__main__":
    main()