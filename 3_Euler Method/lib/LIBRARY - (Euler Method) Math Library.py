"""Pustaka Matematis Mandiri: Metode Euler dan Simulasi Gerak Pegas.

Menyediakan implementasi matematis dari nol untuk menyelesaikan Persamaan
Diferensial Biasa (PDB) skalar dan sistem PDB orde 2 gerak harmonik pegas
menggunakan Metode Euler Eksplisit, Euler Semi-Implisit (Symplectic), serta
Euler Implisit (Backward), lengkap dengan solusi analitik eksak, energi mekanik,
metrik galat, dan estimasi orde konvergensi empiris.

RUMUS MATEMATIS:
- Metode Euler Eksplisit (Skalar):
    y_{i+1} = y_i + h * f(t_i, y_i)
- Model Gerak Pegas (Hukum Hooke & Hukum II Newton):
    m * (d^2x / dt^2) = -k * x   ==>   dx/dt = v,   dv/dt = a = -(k / m) * x
- Iterasi Euler Eksplisit pada Gerak Pegas:
    x_{i+1} = x_i + h * v_i
    v_{i+1} = v_i + h * a_i
    a_{i+1} = -(k / m) * x_{i+1}
    t_{i+1} = t_i + h
- Solusi Analitik Eksak Gerak Pegas (omega = sqrt(k / m)):
    x(t) = x_0 * cos(omega * t) + (v_0 / omega) * sin(omega * t)
- Energi Mekanik Total:
    E(t) = 0.5 * m * v(t)^2 + 0.5 * k * x(t)^2
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence, Tuple


def euler_explicit_step(f: Callable[[float, float], float], t: float, y: float, h: float) -> float:
    """Melakukan satu langkah Metode Euler Eksplisit: y_{i+1} = y_i + h * f(t_i, y_i)."""
    if h <= 0.0:
        raise ValueError("Langkah waktu h harus bernilai positif.")
    return y + h * f(t, y)


def euler_backward_step(
    f: Callable[[float, float], float],
    t: float,
    y: float,
    h: float,
    max_iter: int = 30,
    tol: float = 1e-10,
) -> float:
    """Melakukan satu langkah Metode Euler Implisit via iterasi Newton-Raphson 1D.

    RUMUS MATEMATIS:
        g(y_{i+1}) = y_{i+1} - y_i - h * f(t_{i+1}, y_{i+1}) = 0
    """
    if h <= 0.0:
        raise ValueError("Langkah waktu h harus bernilai positif.")
    t_next = t + h
    y_next = y + h * f(t, y)
    eps = 1e-6

    for _ in range(max_iter):
        g = y_next - y - h * f(t_next, y_next)
        if abs(g) < tol:
            break
        df_dy = (f(t_next, y_next + eps) - f(t_next, y_next - eps)) / (2.0 * eps)
        dg = 1.0 - h * df_dy
        if abs(dg) < 1e-12:
            break
        y_next -= g / dg
    return y_next


def solve_ode_euler(
    f: Callable[[float, float], float],
    t0: float,
    y0: float,
    t_end: float,
    h: float,
    method: str = "explicit",
) -> Tuple[List[float], List[float]]:
    """Menyelesaikan PDB skalar dy/dt = f(t, y) pada selang [t0, t_end] dengan Metode Euler."""
    if h <= 0.0:
        raise ValueError("Langkah waktu h harus bernilai positif.")
    if t_end <= t0:
        raise ValueError("Waktu akhir t_end harus lebih besar dari t0.")
    if method not in ("explicit", "backward"):
        raise ValueError(f"Metode tidak dikenal: '{method}'. Gunakan 'explicit' atau 'backward'.")

    step_fn = euler_explicit_step if method == "explicit" else euler_backward_step
    n_steps = int(math.floor((t_end - t0) / h + 1e-12))

    ts = [float(t0)]
    ys = [float(y0)]
    t, y = float(t0), float(y0)
    for _ in range(n_steps):
        y = step_fn(f, t, y, h)
        t = t + h
        ts.append(t)
        ys.append(y)
    return ts, ys


def solve_spring_euler(
    k: float = 10.0,
    m: float = 0.1,
    x0: float = 0.2,
    v0: float = 0.0,
    t0: float = 0.0,
    t_max: float = 2.0 * math.pi,
    h: float = 0.001,
) -> Dict[str, List[float]]:
    """Mensimulasikan gerak pegas menggunakan Metode Euler Eksplisit.

    RUMUS MATEMATIS:
        x_{i+1} = x_i + h * v_i
        v_{i+1} = v_i + h * a_i
        a_{i+1} = -(k / m) * x_{i+1}
        t_{i+1} = t_i + h
    """
    if k <= 0.0 or m <= 0.0:
        raise ValueError("Konstanta pegas k dan massa m harus bernilai positif.")
    if h <= 0.0 or t_max <= t0:
        raise ValueError("Langkah waktu h harus positif dan t_max > t0.")

    n_steps = int(math.floor((t_max - t0) / h))
    t, x, v = float(t0), float(x0), float(v0)
    a = -(k / m) * x

    ts = [t]
    xs = [x]
    vs = [v]
    accs = [a]

    for _ in range(n_steps):
        x = x + h * v
        v = v + h * a
        a = -(k / m) * x
        t = t + h
        ts.append(t)
        xs.append(x)
        vs.append(v)
        accs.append(a)

    return {"t": ts, "x": xs, "v": vs, "a": accs}


def solve_spring_symplectic(
    k: float = 10.0,
    m: float = 0.1,
    x0: float = 0.2,
    v0: float = 0.0,
    t0: float = 0.0,
    t_max: float = 2.0 * math.pi,
    h: float = 0.001,
) -> Dict[str, List[float]]:
    """Mensimulasikan gerak pegas menggunakan Euler Semi-Implisit (Symplectic) untuk menjaga energi.

    RUMUS MATEMATIS:
        a_i     = -(k / m) * x_i
        v_{i+1} = v_i + h * a_i
        x_{i+1} = x_i + h * v_{i+1}   (memakai kecepatan terbaru)
    """
    if k <= 0.0 or m <= 0.0:
        raise ValueError("Konstanta pegas k dan massa m harus bernilai positif.")
    if h <= 0.0 or t_max <= t0:
        raise ValueError("Langkah waktu h harus positif dan t_max > t0.")

    n_steps = int(math.floor((t_max - t0) / h))
    t, x, v = float(t0), float(x0), float(v0)
    a = -(k / m) * x

    ts = [t]
    xs = [x]
    vs = [v]
    accs = [a]

    for _ in range(n_steps):
        a = -(k / m) * x
        v = v + h * a
        x = x + h * v
        t = t + h
        ts.append(t)
        xs.append(x)
        vs.append(v)
        accs.append(-(k / m) * x)

    return {"t": ts, "x": xs, "v": vs, "a": accs}


def spring_exact_solution(
    ts: Sequence[float],
    k: float = 10.0,
    m: float = 0.1,
    x0: float = 0.2,
    v0: float = 0.0,
) -> Tuple[List[float], List[float]]:
    """Menghitung solusi analitik eksak posisi x(t) dan kecepatan v(t) gerak pegas ideal.

    RUMUS MATEMATIS:
        omega = sqrt(k / m)
        x(t)  = x_0 * cos(omega * t) + (v_0 / omega) * sin(omega * t)
        v(t)  = -x_0 * omega * sin(omega * t) + v_0 * cos(omega * t)
    """
    if k <= 0.0 or m <= 0.0:
        raise ValueError("Konstanta pegas k dan massa m harus bernilai positif.")
    omega = math.sqrt(k / m)
    xs = [x0 * math.cos(omega * t) + (v0 / omega) * math.sin(omega * t) for t in ts]
    vs = [-x0 * omega * math.sin(omega * t) + v0 * math.cos(omega * t) for t in ts]
    return xs, vs


def spring_mechanical_energy(
    xs: Sequence[float], vs: Sequence[float], k: float = 10.0, m: float = 0.1
) -> List[float]:
    """Menghitung energi mekanik total E(t) = 0.5 * m * v^2 + 0.5 * k * x^2."""
    if len(xs) != len(vs) or len(xs) == 0:
        raise ValueError("Panjang posisi xs dan kecepatan vs harus sama dan tidak kosong.")
    return [0.5 * m * (v * v) + 0.5 * k * (x * x) for x, v in zip(xs, vs)]


def compute_error_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    """Menghitung MAE, RMSE, galat maksimum, dan galat akhir antara solusi numerik dan eksak."""
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("Panjang y_true dan y_pred harus sama dan tidak kosong.")
    errs = [abs(float(a) - float(b)) for a, b in zip(y_true, y_pred)]
    n = len(errs)
    return {
        "mae": sum(errs) / n,
        "rmse": math.sqrt(sum(e * e for e in errs) / n),
        "max_error": max(errs),
        "final_error": errs[-1],
    }


def estimate_convergence_order(hs: Sequence[float], errors: Sequence[float]) -> float:
    """Mengestimasi orde konvergensi empiris p melalui regresi log-log: log(E) = p*log(h) + c."""
    pairs = [(math.log(h), math.log(e)) for h, e in zip(hs, errors) if h > 0.0 and e > 1e-15]
    if len(pairs) < 2:
        return float("nan")
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-15 else float("nan")
