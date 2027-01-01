import numpy as np
from experiments.dft_core import (
    benchmark_dft_vs_fft,
    estimate_f0_autocorr,
    estimate_f0_dft,
    extract_spectral_vector,
    preprocess_signal,
)


def run_algorithm_comparison(dataset: dict[str, tuple[int, np.ndarray]]) -> dict:
    f0_rows = []
    for sample_name, (sr, raw_sig) in dataset.items():
        x = preprocess_signal(raw_sig, dc_removal=True, pre_emphasis=0.0)
        f0_dft = estimate_f0_dft(x, sr, n_fft=8192)
        f0_ac = estimate_f0_autocorr(x, sr)
        f0_rows.append({
            "sample": sample_name,
            "f0_dft_hz": round(f0_dft, 2),
            "f0_autocorr_hz": round(f0_ac, 2),
            "diff_hz": round(abs(f0_dft - f0_ac), 2),
        })

    # Matriks jarak kosinus antar-vokal (uji keterpisahan fitur DFT bin)
    names = list(dataset.keys())
    vecs = []
    for name in names:
        sr, raw_sig = dataset[name]
        x = preprocess_signal(raw_sig, dc_removal=True, pre_emphasis=0.95)
        vecs.append(extract_spectral_vector(x, sr))
    sim_matrix = np.zeros((len(names), len(names)))
    for i, vi in enumerate(vecs):
        for j, vj in enumerate(vecs):
            sim_matrix[i, j] = float(np.dot(vi, vj))

    first_sr, first_sig = next(iter(dataset.values()))
    bench = benchmark_dft_vs_fft(first_sig, first_sr, lengths=[256, 512, 1024, 2048])

    return {
        "f0_comparison": f0_rows,
        "cosine_similarity_labels": names,
        "cosine_similarity_matrix": sim_matrix.tolist(),
        "complexity_benchmark": bench,
    }