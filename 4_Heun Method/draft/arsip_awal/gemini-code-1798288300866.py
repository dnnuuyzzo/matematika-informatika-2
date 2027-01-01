import numpy as np


def make_time_grid(t0: float, tf: float, h: float) -> np.ndarray:
    n_steps = int(np.floor((tf - t0) / h + 1e-12))
    grid = t0 + np.arange(n_steps + 1) * h
    if grid[-1] < tf - 1e-12:
        grid = np.append(grid, tf)
    return grid


def solve_euler(f, y0, t0: float, tf: float, h: float):
    t = make_time_grid(t0, tf, h)
    y = np.zeros((len(t), len(y0)), dtype=float)
    y[0] = y0
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        y[i + 1] = y[i] + dt * f(t[i], y[i])
    return t, y


def solve_rk2_generalized(f, y0, t0: float, tf: float, h: float, alpha: float = 1.0):
    """
    Keluarga RK2 eksplisit berparameter alpha:
    - alpha = 1.0 -> Heun
    - alpha = 0.5 -> Midpoint
    - alpha = 2/3 -> Ralston
    """
    if alpha <= 0:
        raise ValueError("alpha harus > 0")
    t = make_time_grid(t0, tf, h)
    y = np.zeros((len(t), len(y0)), dtype=float)
    y[0] = y0
    w2 = 1.0 / (2.0 * alpha)
    w1 = 1.0 - w2
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        k1 = f(t[i], y[i])
        k2 = f(t[i] + alpha * dt, y[i] + alpha * dt * k1)
        y[i + 1] = y[i] + dt * (w1 * k1 + w2 * k2)
    return t, y


def solve_heun(f, y0, t0: float, tf: float, h: float):
    return solve_rk2_generalized(f, y0, t0, tf, h, alpha=1.0)


def solve_rk4(f, y0, t0: float, tf: float, h: float):
    t = make_time_grid(t0, tf, h)
    y = np.zeros((len(t), len(y0)), dtype=float)
    y[0] = y0
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        k1 = f(t[i], y[i])
        k2 = f(t[i] + 0.5 * dt, y[i] + 0.5 * dt * k1)
        k3 = f(t[i] + 0.5 * dt, y[i] + 0.5 * dt * k2)
        k4 = f(t[i] + dt, y[i] + dt * k3)
        y[i + 1] = y[i] + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


def solve_heun_ablation(f, y0, t0: float, tf: float, h: float, use_corrector: bool = True, corrector_iters: int = 1):
    """Ablasi komponen Heun: tanpa korektor (=Euler), 1x korektor (Heun), atau iterasi korektor."""
    if not use_corrector:
        return solve_euler(f, y0, t0, tf, h)
    t = make_time_grid(t0, tf, h)
    y = np.zeros((len(t), len(y0)), dtype=float)
    y[0] = y0
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        k1 = f(t[i], y[i])
        y_pred = y[i] + dt * k1
        for _ in range(max(1, corrector_iters)):
            k2 = f(t[i + 1], y_pred)
            y_pred = y[i] + 0.5 * dt * (k1 + k2)
        y[i + 1] = y_pred
    return t, y


SOLVERS = {
    "Euler": solve_euler,
    "Heun (RK2)": solve_heun,
    "Midpoint (RK2)": lambda f, y0, t0, tf, h: solve_rk2_generalized(f, y0, t0, tf, h, alpha=0.5),
    "Ralston (RK2)": lambda f, y0, t0, tf, h: solve_rk2_generalized(f, y0, t0, tf, h, alpha=2.0 / 3.0),
    "RK4": solve_rk4,
}