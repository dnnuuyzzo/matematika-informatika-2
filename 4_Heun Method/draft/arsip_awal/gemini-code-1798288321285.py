import numpy as np
from core.systems import OscillatorParams, duffing_damped_ode, mechanical_energy
from core.solvers import solve_heun, solve_rk4
from core.metrics import compute_error_metrics


def run_regime_and_nonlinear_experiment(tf: float = 15.0, h: float = 0.02):
    """
    Tujuan: Menguji ketahanan Heun lintas rezim redaman dan non-linearitas Duffing.
    Variabel uji: skenario (underdamped, critically damped, overdamped, cubic Duffing, forced).
    """
    m, k = 1.5, 26.8
    b_crit = 2.0 * np.sqrt(k * m)

    scenarios = {
        "Underdamped": OscillatorParams(m=m, k=k, b=0.9),
        "Critical Damped": OscillatorParams(m=m, k=k, b=b_crit),
        "Overdamped": OscillatorParams(m=m, k=k, b=3.0 * b_crit),
        "Duffing (beta=12)": OscillatorParams(m=m, k=k, b=0.9, beta_cubic=12.0),
        "Forced Resonant": OscillatorParams(m=m, k=k, b=0.9, force_amp=15.0, force_freq=np.sqrt(k / m)),
    }

    output = {}
    for name, params in scenarios.items():
        f = duffing_damped_ode(params)
        y0 = np.array([params.x0, params.v0], dtype=float)
        t, y_heun = solve_heun(f, y0, 0.0, tf, h)
        _, y_ref = solve_rk4(f, y0, 0.0, tf, h / 4.0)
        # Subsample referensi ke grid Heun
        y_ref_sub = y_ref[::4][: len(t)]
        metrics = compute_error_metrics(y_heun[:, 0], y_ref_sub[:, 0])
        e_heun = mechanical_energy(y_heun[:, 0], y_heun[:, 1], params)
        e_ref = mechanical_energy(y_ref_sub[:, 0], y_ref_sub[:, 1], params)
        output[name] = {
            "t": t,
            "x_heun": y_heun[:, 0],
            "x_ref": y_ref_sub[:, 0],
            "energy_drift": float(np.max(np.abs(e_heun - e_ref))),
            "metrics": metrics,
        }
    return output