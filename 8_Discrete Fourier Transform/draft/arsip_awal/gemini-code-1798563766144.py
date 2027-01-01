import numpy as np
from experiments.dft_core import estimate_f0_dft, fft_spectrum, preprocess_signal


def run_hyperparam_experiment(dataset: dict[str, tuple[int, np.ndarray]]) -> list[dict]:
    """Menguji pengaruh frame_sec, zero_pad_factor, dan pre_emphasis pada estimasi F0."""
    frame_secs = [0.05, 0.15, 0.50]
    pad_factors = [1, 2, 4]
    pre_emphs = [0.0, 0.95]
    results = []

    for sample_name, (sr, raw_sig) in dataset.items():
        for f_sec in frame_secs:
            win_len = min(len(raw_sig), max(256, int(sr * f_sec)))
            start = max(0, (len(raw_sig) - win_len) // 2)
            seg = raw_sig[start : start + win_len]

            for pad in pad_factors:
                n_fft = int(2 ** np.ceil(np.log2(max(2, win_len * pad))))
                for alpha in pre_emphs:
                    x = preprocess_signal(seg, dc_removal=True, pre_emphasis=alpha)
                    f0 = estimate_f0_dft(x, sr, n_fft=n_fft)
                    freqs, mag = fft_spectrum(x, sr, n_fft=n_fft)
                    df = sr / n_fft
                    # Metrik konsentrasi energi di sekitar puncak F0 (+/- 40 Hz)
                    band = np.abs(freqs - f0) <= 40.0
                    energy_conc = float(np.sum(mag[band] ** 2) / (np.sum(mag ** 2) + 1e-12))
                    results.append({
                        "sample": sample_name,
                        "frame_sec": f_sec,
                        "pad_factor": pad,
                        "n_fft": n_fft,
                        "df_hz": round(df, 2),
                        "pre_emphasis": alpha,
                        "f0_hz": round(f0, 2),
                        "energy_conc_80hz": round(energy_conc, 4),
                    })
    return results