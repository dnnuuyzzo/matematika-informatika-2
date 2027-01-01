import numpy as np
from core.systems import OscillatorParams, linear_damped_ode, exact_underdamped
from core.solvers import solve_heun_ablation
from core.metrics import compute_error_metrics


def run_ablation_study(params: OscillatorParams, tf: float = 20.0, h: float = 0.05):
    """
    Tujuan: Ablation study komponen korektor pada metode Heun.
    Variabel uji: (use_corrector, corrector_iters).
    """
    f = linear_damped_ode(params)
    y0 = np.array([params.x0, params.v0], dtype=float)
    configs = [
        ("No Corrector (Euler)", False, 0),
        ("Heun 1x Corrector", True, 1),
        ("Heun 2x Fixed-Point", True, 2),
        ("Heun 3x Fixed-Point", True, 3),
    ]
    rows = []
    for label, use_corr, iters in configs:
        t, y = solve_heun_ablation(f, y0, 0.0, tf, h, use_corrector=use_corr, corrector_iters=iters)
        x_exact = exact_underdamped(t, params)
        m = compute_error_metrics(y[:, 0], x_exact)
        rows.append({"config": label, **m})
    return rows