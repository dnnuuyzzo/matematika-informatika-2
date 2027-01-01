import numpy as np
from experiments.audio_io import trim_voiced_segment
from experiments.dft_core import estimate_f0_dft, preprocess_signal


def run_ablation_and_noise_study(dataset: dict[str, tuple[int, np.ndarray]], snr_db_levels: list[float] | None = None) -> list[dict]:
    """Ablation komponen preprocessing + ketahanan F0 terhadap penambahan noise."""
    if snr_db_levels is None:
        snr_db_levels = [np.inf, 20.0, 10.0, 0.0]

    configs = [
        ("raw_no_trim_no_dc", False, 0.0, False),
        ("dc_only", False, 0.0, True),
        ("trim_plus_dc", True, 0.0, True),
        ("trim_dc_preemph", True, 0.95, True),
    ]

    rng = np.random.default_rng(42)
    rows = []

    for sample_name, (sr, raw_sig) in dataset.items():
        clean_f0 = estimate_f0_dft(preprocess_signal(trim_voiced_segment(raw_sig, sr), True, 0.0, True), sr, n_fft=8192)

        for snr_db in snr_db_levels:
            if np.isinf(snr_db):
                noisy = raw_sig.copy()
            else:
                sig_power = np.mean(raw_sig ** 2) + 1e-12
                noise_power = sig_power / (10.0 ** (snr_db / 10.0))
                noise = rng.normal(0.0, np.sqrt(noise_power), size=len(raw_sig))
                noisy = raw_sig + noise

            for cfg_name, do_trim, pre_emph, dc_rem in configs:
                seg = trim_voiced_segment(noisy, sr) if do_trim else noisy
                x = preprocess_signal(seg, dc_removal=dc_rem, pre_emphasis=pre_emph, peak_norm=True)
                f0_est = estimate_f0_dft(x, sr, n_fft=8192)
                abs_err = abs(f0_est - clean_f0)
                rows.append({
                    "sample": sample_name,
                    "snr_db": "clean" if np.isinf(snr_db) else snr_db,
                    "config": cfg_name,
                    "f0_est_hz": round(f0_est, 2),
                    "abs_err_vs_clean_hz": round(abs_err, 2),
                })
    return rows