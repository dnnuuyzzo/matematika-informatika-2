import math
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np


def prediksi_konsentrasi(
    dose: float, volume: float, clearance: float, time: Union[float, np.ndarray]
) -> Union[float, np.ndarray]:
    if volume <= 0:
        raise ValueError("Volume distribusi harus bernilai positif (> 0).")
    k_el = clearance / volume
    if isinstance(time, np.ndarray):
        return (dose / volume) * np.exp(-k_el * time)
    return (dose / volume) * math.exp(-k_el * time)


def turunan_numerik_1d(func: Callable[[float], float], x: float, h: float = 1e-5) -> Tuple[float, float]:
    f_plus = func(x + h)
    f_mid = func(x)
    f_minus = func(x - h)
    grad = (f_plus - f_minus) / (2.0 * h)
    hess = (f_plus - 2.0 * f_mid + f_minus) / (h * h)
    return grad, hess


def newton_raphson_root_1d(
    func: Callable[[float], float],
    dfunc: Optional[Callable[[float], float]],
    x0: float,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> Tuple[float, List[Tuple[int, float, float, float]]]:
    x = float(x0)
    history: List[Tuple[int, float, float, float]] = []
    for i in range(1, max_iter + 1):
        fx = func(x)
        dfx = dfunc(x) if dfunc is not None else turunan_numerik_1d(func, x)[0]
        if abs(dfx) < 1e-12:
            break
        x_new = x - fx / dfx
        history.append((i, x, fx, x_new))
        x = x_new
        if abs(fx) < tol or abs(history[-1][3] - history[-1][1]) < tol:
            break
    return x, history


def newton_raphson_opt(
    func: Callable[[float], float],
    x0: float,
    max_iter: int = 50,
    tol: float = 1e-4,
    alpha: float = 0.5,
) -> Tuple[float, int, List[Tuple[int, float, float]]]:
    x = float(x0)
    history = [(0, x, func(x))]
    for i in range(1, max_iter + 1):
        grad, hess = turunan_numerik_1d(func, x)
        denom = hess if hess < -1e-6 else -abs(hess) - 1e-2
        x_new = x + alpha * (-grad / denom)
        history.append((i, x_new, func(x_new)))
        if abs(x_new - x) < tol:
            x = x_new
            break
        x = x_new
    return x, len(history), history


def log_likelihood_pasien(
    obs_data: List[Tuple[float, float]], dose: float, volume: float, clearance: float, sigma: float
) -> float:
    if sigma <= 0 or volume <= 0:
        return -1e9
    sse = sum((y_obs - float(prediksi_konsentrasi(dose, volume, clearance, t))) ** 2 for t, y_obs in obs_data)
    return -(len(obs_data) / 2.0) * math.log(2.0 * math.pi * sigma * sigma) - sse / (2.0 * sigma * sigma)


def estimasi_newton_raphson_pasien(
    obs_data: List[Tuple[float, float]],
    dose: float,
    V0: float = 20.0,
    Cl0: float = 4.0,
    sigma0: float = 1.0,
    alpha: float = 0.5,
    max_iter: int = 50,
    tol: float = 1e-4,
) -> Tuple[float, float, float, List[Tuple[int, float, float, float, float]]]:
    V, Cl, sigma = V0, Cl0, sigma0
    history = []
    for it in range(1, max_iter + 1):
        sse = sum((y_obs - float(prediksi_konsentrasi(dose, V, Cl, t))) ** 2 for t, y_obs in obs_data)
        sigma_new = math.sqrt(max(sse / len(obs_data), 1e-6))

        gV, hV = turunan_numerik_1d(lambda v: log_likelihood_pasien(obs_data, dose, v, Cl, sigma_new), V)
        V_new = max(V + alpha * (-gV / (hV if hV < -1e-6 else -abs(hV) - 1e-2)), 0.1)

        gCl, hCl = turunan_numerik_1d(lambda c: log_likelihood_pasien(obs_data, dose, V_new, c, sigma_new), Cl)
        Cl_new = max(Cl + alpha * (-gCl / (hCl if hCl < -1e-6 else -abs(hCl) - 1e-2)), 0.01)

        ll_after = log_likelihood_pasien(obs_data, dose, V_new, Cl_new, sigma_new)
        history.append((it, V_new, Cl_new, sigma_new, ll_after))

        if max(abs(V_new - V), abs(Cl_new - Cl), abs(sigma_new - sigma)) < tol:
            V, Cl, sigma = V_new, Cl_new, sigma_new
            break
        V, Cl, sigma = V_new, Cl_new, sigma_new
    return V, Cl, sigma, history


def annuity_interest_rate_nr(
    principal: float, payment: float, n_months: int, r0: float = 0.01, max_iter: int = 50, tol: float = 1e-10
) -> Tuple[float, int]:
    """Menentukan suku bunga bulanan r dari persamaan anuitas: P * r - A * (1 - (1+r)^-n) = 0."""
    def f(r: float) -> float:
        return principal * r - payment * (1.0 - (1.0 + r) ** (-n_months))

    def df(r: float) -> float:
        return principal - payment * n_months * ((1.0 + r) ** (-n_months - 1))

    r_est, hist = newton_raphson_root_1d(f, df, r0, max_iter=max_iter, tol=tol)
    return r_est, len(hist)


def custom_gradient_descent_pk(
    obs_data: List[Tuple[float, float]],
    dose: float,
    V0: float = 20.0,
    Cl0: float = 4.0,
    lr: float = 0.001,
    max_iter: int = 500,
    tol: float = 1e-5,
) -> Dict[str, float]:
    V, Cl = V0, Cl0
    iters = 0
    for iters in range(1, max_iter + 1):
        dV, dCl = 0.0, 0.0
        for t, y_obs in obs_data:
            k_el = Cl / V
            exp_val = math.exp(-k_el * t)
            err = (dose / V) * exp_val - y_obs
            dV += 2.0 * err * (-(dose / (V * V)) * exp_val * (1.0 - k_el * t))
            dCl += 2.0 * err * (-(dose / (V * V)) * exp_val * t)

        V_new = max(0.1, V - lr * dV)
        Cl_new = max(0.001, Cl - lr * dCl)
        if abs(V_new - V) < tol and abs(Cl_new - Cl) < tol:
            V, Cl = V_new, Cl_new
            break
        V, Cl = V_new, Cl_new
    return {"V": V, "Cl": Cl, "K": Cl / V, "iter": iters}
