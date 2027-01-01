import time
import numpy as np
from core.systems import OscillatorParams, linear_damped_ode, exact_underdamped
from core.solvers import SOLVERS
from core.metrics import compute_error_metrics


def run_algorithm_comparison(base_params: OscillatorParams, tf: float = 20.0, h: float = 0.05):
    """
    Tujuan: Membandingkan Heun dengan Euler, varian RK2 lain (Midpoint, Ralston), dan RK4.
    Variabel uji: solver_name.
    """
    f = linear_damped_ode(base_params)
    y0 = np.array([base_params.x0, base_params.v0], dtype=float)
    results = {}

    for name, solver in SOLVERS.items():
        t0_wall = time.perf_counter()
        t, y = solver(f, y0, 0.0, tf, h)
        elapsed_ms = (time.perf_counter() - t0_wall) * 1000.0
        x_ref = exact_underdamped(t, base_params)
        metrics = compute_error_metrics(y[:, 0], x_ref)
        results[name] = {"t": t, "y": y, "runtime_ms": elapsed_ms, "metrics": metrics}
    return results