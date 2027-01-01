from pathlib import Path
import numpy as np

from .ablation import ablate_nuft_jitter, ablate_sft_topk, ablate_stft_windowing
from .datasets import make_chirp, make_multitone
from .metrics import benchmark_callable, mse, paired_t_test, paper_reference_table_non_mri
from .transforms import run_dft, run_fft, run_frft_approx
from .visualizer import plot_ablation_topk, plot_scaling_and_memory, plot_stft_ablation


def main():
    out_dir = Path("outputs")

    # Eksperimen 1: Skalabilitas waktu & memori (DFT vs FFT)
    sizes = [128, 256, 512, 1024, 2048]
    dft_ms, fft_ms = [], []
    for n in sizes:
        _, sig = make_multitone(n=n, noise_std=0.05)
        r_dft = benchmark_callable(lambda s=sig: run_dft(s), repeats=3)
        r_fft = benchmark_callable(lambda s=sig: run_fft(s), repeats=5)
        dft_ms.append(r_dft["mean_ms"])
        fft_ms.append(r_fft["mean_ms"])

    _, sig_1k = make_multitone(n=1024, noise_std=0.05)
    mem_summary = {
        "DFT": benchmark_callable(lambda: run_dft(sig_1k), repeats=2)["peak_mem_mb"],
        "FFT": benchmark_callable(lambda: run_fft(sig_1k), repeats=3)["peak_mem_mb"],
        "FrFT(0.5)": benchmark_callable(lambda: run_frft_approx(sig_1k, 0.5), repeats=3)["peak_mem_mb"],
    }
    plot_scaling_and_memory(sizes, fft_ms, dft_ms, mem_summary, out_dir)

    # Uji signifikansi (contoh pada N=1024)
    t_dft = benchmark_callable(lambda: run_dft(sig_1k), repeats=5)["raw_times_ms"]
    t_fft = benchmark_callable(lambda: run_fft(sig_1k), repeats=5)["raw_times_ms"]
    p_val = paired_t_test(t_dft, t_fft)
    print(f"[Exp 1] Paired t-test DFT vs FFT (N=1024): p={p_val:.4e}")

    # Eksperimen 2: Variasi noise & hyperparameter FrFT
    _, sig_chirp = make_chirp(n=1024, noise_std=0.1)
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        spec_fr = run_frft_approx(sig_chirp, alpha=alpha)
        recon_fr = np.real(np.fft.ifft(spec_fr))
        print(f"[Exp 2] FrFT alpha={alpha:.2f} -> MSE={mse(sig_chirp, recon_fr):.5f}")

    # Eksperimen 3: Ablation SFT Top-K
    sft_rows = ablate_sft_topk()
    plot_ablation_topk(sft_rows, out_dir)
    print("[Exp 3] SFT Top-K ablation:", sft_rows)

    # Eksperimen 4: Ablation STFT windowing & NUFT jitter
    stft_rows = ablate_stft_windowing()
    plot_stft_ablation(stft_rows, out_dir)
    nuft_rows = ablate_nuft_jitter()
    print("[Exp 4] STFT ablation:", stft_rows)
    print("[Exp 4] NUFT jitter ablation:", nuft_rows)

    # Konteks pembanding eksternal (bukan hasil run lokal)
    ref = paper_reference_table_non_mri()
    print("[Ref Jurnal Non-MRI] FFT MSE speech/img:", ref["FFT"]["mse_speech"], ref["FFT"]["mse_image"])


if __name__ == "__main__":
    main()