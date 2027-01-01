import time
import numpy as np
from core.systems import OscillatorParams, linear_damped_ode, exact_underdamped
from core.solvers import solve_heun
from core.metrics import compute_error_metrics


def run_step_size_experiment(base_params: OscillatorParams, tf: float = 20.0):
    """
    Tujuan: Mengukur konvergensi orde-2 Heun dan trade-off akurasi vs waktu komputasi.
    Variabel uji: h in [0.2, 0.1, 0.05, 0.02, 0.01, 0.005].
    """
    f = linear_damped_ode(base_params)
    y0 = np.array([base_params.x0, base_params.v0], dtype=float)
    step_sizes = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005]
    rows = []

    for h in step_sizes:
        t0_wall = time.perf_counter()
        t, y = solve_heun(f, y0, 0.0, tf, h)
        elapsed_ms = (time.perf_counter() - t0_wall) * 1000.0
        x_exact = exact_underdamped(t, base_params)
        m = compute_error_metrics(y[:, 0], x_exact)
        rows.append({"h": h, "runtime_ms": elapsed_ms, **m})
    return rows