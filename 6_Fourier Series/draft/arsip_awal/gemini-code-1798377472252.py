from __future__ import annotations
import numpy as np
from .approximators import reconstruct_fourier
from .metrics import evaluate_reconstruction


def run_ablation_study(
    x: np.ndarray,
    t: np.ndarray,
    f0: float,
    fs: float,
    n_harmonics: int = 15,
) -> list[dict[str, float | str]]:
    """Ablation study: menguji dampak pelepasan tiap komponen terhadap kualitas."""
    configs = [
        ("full_model", dict(n_harmonics=n_harmonics, f_min=20.0, f_max=20_000.0, include_dc=True, window_mode="none")),
        ("no_dc_offset", dict(n_harmonics=n_harmonics, f_min=20.0, f_max=20_000.0, include_dc=False, window_mode="none")),
        ("no_high_cutoff_40k", dict(n_harmonics=n_harmonics, f_min=0.0, f_max=40_000.0, include_dc=True, window_mode="none")),
        ("with_lanczos_sigma", dict(n_harmonics=n_harmonics, f_min=20.0, f_max=20_000.0, include_dc=True, window_mode="lanczos")),
        ("low_order_n3", dict(n_harmonics=3, f_min=20.0, f_max=20_000.0, include_dc=True, window_mode="none")),
    ]
    rows: list[dict[str, float | str]] = []
    for label, kwargs in configs:
        q = reconstruct_fourier(x, t, f0=f0, fs=fs, **kwargs)
        metrics = evaluate_reconstruction(x, q, fs=fs)
        rows.append({"variant": label, **metrics})
    return rows