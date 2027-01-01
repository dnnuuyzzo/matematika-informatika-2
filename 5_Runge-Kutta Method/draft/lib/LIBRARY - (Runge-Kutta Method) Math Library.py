from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import math
import numpy as np


@dataclass
class SolverResult:
    name: str
    xs: np.ndarray
    ys: np.ndarray
    func_evals: int


@dataclass
class ODEProblem:
    name: str
    category: str
    f: Callable[[float, float], float]
    exact: Optional[Callable[[np.ndarray], np.ndarray]]
    x0: float
    y0: float
    x_end: float


def euler_step(f: Callable[[float, float], float], x: float, y: float, h: float) -> Tuple[float, int]:
    return y + h * f(x, y), 1


def rk2_heun_step(f: Callable[[float, float], float], x: float, y: float, h: float) -> Tuple[float, int]:
    k1 = f(x, y)
    k2 = f(x + h, y + h * k1)
    return y + 0.5 * h * (k1 + k2), 2


def rk2_ralston_step(f: Callable[[float, float], float], x: float, y: float, h: float) -> Tuple[float, int]:
    k1 = f(x, y)
    k2 = f(x + 0.75 * h, y + 0.75 * h * k1)
    return y + h * ((1.0 / 3.0) * k1 + (2.0 / 3.0) * k2), 2


def rk3_classical_step(
    f: Callable[[float, float], float],
    x: float,
    y: float,
    h: float,
    weights: Tuple[float, float, float] = (1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0),
) -> Tuple[float, int]:
    w1, w2, w3 = weights
    k1 = h * f(x, y)
    k2 = h * f(x + 0.5 * h, y + 0.5 * k1)
    k3 = h * f(x + h, y - k1 + 2.0 * k2)
    return y + (w1 * k1 + w2 * k2 + w3 * k3), 3


def rk3_ralston_step(f: Callable[[float, float], float], x: float, y: float, h: float) -> Tuple[float, int]:
    k1 = f(x, y)
    k2 = f(x + 0.5 * h, y + 0.5 * h * k1)
    k3 = f(x + 0.75 * h, y + 0.75 * h * k2)
    return y + h * ((2.0 / 9.0) * k1 + (3.0 / 9.0) * k2 + (4.0 / 9.0) * k3), 3


def rk4_classical_step(f: Callable[[float, float], float], x: float, y: float, h: float) -> Tuple[float, int]:
    k1 = f(x, y)
    k2 = f(x + 0.5 * h, y + 0.5 * h * k1)
    k3 = f(x + 0.5 * h, y + 0.5 * h * k2)
    k4 = f(x + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 4


def solve_ode(
    f: Callable[[float, float], float],
    x0: float,
    y0: float,
    x_end: float,
    h: float,
    step_fn: Callable,
    name: str = "solver",
) -> SolverResult:
    n_steps = max(1, int(math.ceil((x_end - x0) / h - 1e-12)))
    xs = np.empty(n_steps + 1, dtype=float)
    ys = np.empty(n_steps + 1, dtype=float)
    xs[0], ys[0] = x0, y0
    evals = 0
    for i in range(n_steps):
        h_curr = min(h, x_end - xs[i])
        xs[i + 1] = xs[i] + h_curr
        ys[i + 1], n_fe = step_fn(f, xs[i], ys[i], h_curr)
        evals += n_fe
    return SolverResult(name=name, xs=xs, ys=ys, func_evals=evals)


def get_benchmark_problems() -> List[ODEProblem]:
    return [
        ODEProblem(
            name="Poly3_Standard",
            category="polynomial_cubic",
            f=lambda x, y: -2.0 * x**3 + 12.0 * x**2 - 20.0 * x + 8.5,
            exact=lambda x: -0.5 * x**4 + 4.0 * x**3 - 10.0 * x**2 + 8.5 * x + 1.0,
            x0=0.0, y0=1.0, x_end=1.0,
        ),
        ODEProblem(
            name="Decay_Exp",
            category="linear_decay",
            f=lambda x, y: -1.5 * y,
            exact=lambda x: np.exp(-1.5 * x),
            x0=0.0, y0=1.0, x_end=2.0,
        ),
        ODEProblem(
            name="Nonlinear_Riccati",
            category="nonlinear_coupling",
            f=lambda x, y: y - 0.2 * y**2 + math.sin(2.0 * x),
            exact=None,
            x0=0.0, y0=0.5, x_end=2.0,
        ),
        ODEProblem(
            name="Oscillatory_Trig",
            category="high_frequency",
            f=lambda x, y: 6.0 * math.cos(6.0 * x) - 0.5 * y,
            exact=lambda x: (6.0 * (0.5 * np.cos(6.0 * x) + 6.0 * np.sin(6.0 * x)) / 36.25)
            + (1.0 - 3.0 / 36.25) * np.exp(-0.5 * x),
            x0=0.0, y0=1.0, x_end=3.0,
        ),
    ]


def compute_metrics(res: SolverResult, prob: ODEProblem, ref_xs=None, ref_ys=None) -> Dict[str, float]:
    y_ref = prob.exact(res.xs) if prob.exact is not None else np.interp(res.xs, ref_xs, ref_ys)
    err = np.abs(res.ys - y_ref)
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(err)),
        "max_err": float(np.max(err)),
        "final_err": float(err[-1]),
        "func_evals": res.func_evals,
    }


def estimate_convergence_order(hs: List[float], errors: List[float]) -> float:
    hs_arr = np.asarray(hs, dtype=float)
    err_arr = np.asarray(errors, dtype=float)
    mask = (err_arr > 1e-14) & np.isfinite(err_arr)
    if np.sum(mask) < 2:
        return float("nan")
    slope, _ = np.polyfit(np.log(hs_arr[mask]), np.log(err_arr[mask]), 1)
    return float(slope)
