"""
Library Matematis Mandiri: Metode Heun (Runge-Kutta Orde 2 / Prediktor-Korektor).

Modul ini menyediakan implementasi numerik murni dari nol (tanpa pembungkus SciPy)
untuk menyelesaikan Persamaan Diferensial Biasa (PDB) skalar dan sistem PDB vektor
menggunakan Metode Heun, Metode Heun Iteratif, keluarga umum Runge-Kutta Orde 2,
serta pembanding Metode Euler Eksplisit. Modul ini juga memuat model fisis dan solusi
analitik eksak osilator harmonik teredam untuk tiga rezim redaman, osilator non-linear
Duffing, perhitungan energi mekanik, metrik galat, dan estimasi orde konvergensi.

RUMUS MATEMATIS:
1. Bentuk Umum Runge-Kutta Orde 2 (RK2):
       y_{n+1} = y_n + (a_1 * k_1 + a_2 * k_2) * h
       k_1 = f(t_n, y_n)
       k_2 = f(t_n + p_1 * h, y_n + q_11 * k_1 * h)
   dengan syarat kecocokan deret Taylor orde 2:
       a_1 + a_2 = 1,   a_2 * p_1 = 1/2,   a_2 * q_11 = 1/2

2. Metode Heun Skalar (a_1 = a_2 = 1/2, p_1 = q_11 = 1):
       k_1 = f(t_n, y_n)                      [kemiringan awal]
       y_pred = y_n + h * k_1                 [prediktor Euler]
       k_2 = f(t_n + h, y_pred)               [kemiringan di titik prediksi]
       y_{n+1} = y_n + (h / 2) * (k_1 + k_2)  [korektor trapesium eksplisit]
   Galat pemotongan lokal: O(h^3), galat global: O(h^2).

3. Metode Heun Iteratif (Korektor Berulang):
       y^{(0)}_{n+1} = y_n + h * f(t_n, y_n)
       y^{(j+1)}_{n+1} = y_n + (h / 2) * [f(t_n, y_n) + f(t_n + h, y^{(j)}_{n+1})]
   diulang hingga |y^{(j+1)}_{n+1} - y^{(j)}_{n+1}| < epsilon.

4. Sistem PDB Vektor y' = f(t, y) untuk Osilator Harmonik Teredam:
       m * x'' + b * x' + k * x = 0
   direduksi dengan y = [x, v]^T (v = dx/dt):
       dx/dt = v
       dv/dt = -(b / m) * v - (k / m) * x

5. Solusi Analitik Eksak Osilator Harmonik Teredam (Delta = b^2 - 4*m*k, alpha = gamma = b / (2*m)):
   - Underdamped (Delta < 0), omega_d = sqrt(k/m - gamma^2):
       x(t) = exp(-gamma * t) * (A * cos(omega_d * t) + B * sin(omega_d * t))
       A = x_0,   B = (v_0 + gamma * x_0) / omega_d
   - Critically Damped (Delta = 0):
       x(t) = (A + B * t) * exp(-gamma * t)
       A = x_0,   B = v_0 + gamma * x_0
   - Overdamped (Delta > 0), r_{1,2} = (-b +/- sqrt(Delta)) / (2*m):
       x(t) = C_1 * exp(r_1 * t) + C_2 * exp(r_2 * t)
       C_1 = (v_0 - r_2 * x_0) / (r_1 - r_2),   C_2 = (r_1 * x_0 - v_0) / (r_1 - r_2)

6. Energi Mekanik Sistem Pegas-Massa:
       E(t) = (1/2) * m * v(t)^2 + (1/2) * k * x(t)^2
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence, Tuple


ScalarODE = Callable[[float, float], float]
VectorODE = Callable[[float, Sequence[float]], List[float]]


def _validate_interval(t0: float, t_end: float, h: float) -> None:
    """Memvalidasi parameter interval integrasi dan ukuran langkah h."""
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    if t_end <= t0:
        raise ValueError(
            f"Waktu akhir t_end harus lebih besar dari t0, diterima t0={t0}, t_end={t_end}."
        )


def _validate_oscillator_params(m: float, k: float, b: float) -> None:
    """Memvalidasi parameter fisis massa m, konstanta pegas k, dan redaman b."""
    if m <= 0.0:
        raise ValueError(f"Massa m harus positif, diterima m={m}.")
    if k <= 0.0:
        raise ValueError(f"Konstanta pegas k harus positif, diterima k={k}.")
    if b < 0.0:
        raise ValueError(f"Koefisien redaman b tidak boleh negatif, diterima b={b}.")


def _build_time_grid(t0: float, t_end: float, h: float) -> List[float]:
    """Menyusun grid waktu deterministik dari t0 sampai t_end dengan langkah h."""
    _validate_interval(t0, t_end, h)
    n_steps = max(1, int(math.ceil((t_end - t0) / h - 1e-12)))
    grid = [t0]
    for i in range(1, n_steps):
        grid.append(t0 + i * h)
    grid.append(t_end)
    return grid


def euler_explicit_step(f: ScalarODE, t: float, y: float, h: float) -> float:
    """
    Satu langkah Metode Euler Eksplisit (Orde 1) sebagai pembanding prediktor.

    RUMUS MATEMATIS:
        y_{n+1} = y_n + h * f(t_n, y_n)
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    # y_{n+1} = y_n + h * f(t_n, y_n)
    return y + h * f(t, y)


def rk2_general_step(
    f: ScalarODE, t: float, y: float, h: float, a2: float = 0.5
) -> float:
    """
    Satu langkah bentuk umum Metode Runge-Kutta Orde 2 (RK2) dengan parameter bebas a_2.

    RUMUS MATEMATIS:
        a_1 = 1 - a_2,   p_1 = 1 / (2 * a_2),   q_11 = 1 / (2 * a_2)
        k_1 = f(t_n, y_n)
        k_2 = f(t_n + p_1 * h, y_n + q_11 * k_1 * h)
        y_{n+1} = y_n + (a_1 * k_1 + a_2 * k_2) * h

    Kasus khusus:
        a_2 = 1/2 -> Metode Heun
        a_2 = 1   -> Metode Titik Tengah (Midpoint)
        a_2 = 2/3 -> Metode Ralston
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    if a2 <= 0.0 or a2 > 1.0:
        raise ValueError(f"Parameter RK2 a2 harus pada interval (0, 1], diterima a2={a2}.")

    # Syarat orde 2: a1 + a2 = 1, a2 * p1 = 1/2, a2 * q11 = 1/2
    a1 = 1.0 - a2
    p1 = 0.5 / a2
    q11 = 0.5 / a2

    k1 = f(t, y)
    k2 = f(t + p1 * h, y + q11 * k1 * h)
    return y + (a1 * k1 + a2 * k2) * h


def heun_scalar_step(f: ScalarODE, t: float, y: float, h: float) -> float:
    """
    Satu langkah Metode Heun skalar (Prediktor-Korektor, 1 kali koreksi).

    RUMUS MATEMATIS:
        k_1 = f(t_n, y_n)
        y_pred = y_n + h * k_1
        k_2 = f(t_n + h, y_pred)
        y_{n+1} = y_n + (h / 2) * (k_1 + k_2)
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")

    # Tahap prediktor (Euler eksplisit)
    k1 = f(t, y)
    y_pred = y + h * k1

    # Tahap korektor (rata-rata kemiringan awal dan ujung interval)
    k2 = f(t + h, y_pred)
    return y + 0.5 * h * (k1 + k2)


def heun_iterative_step(
    f: ScalarODE,
    t: float,
    y: float,
    h: float,
    tol: float = 1e-10,
    max_iter: int = 50,
) -> Tuple[float, int]:
    """
    Satu langkah Metode Heun Iteratif dengan pengulangan korektor hingga konvergen.

    RUMUS MATEMATIS:
        k_1 = f(t_n, y_n)
        y^{(0)}_{n+1} = y_n + h * k_1
        y^{(j+1)}_{n+1} = y_n + (h / 2) * (k_1 + f(t_n + h, y^{(j)}_{n+1}))
        Henti ketika |y^{(j+1)}_{n+1} - y^{(j)}_{n+1}| < tol.

    Mengembalikan tuple (y_next, jumlah_iterasi_korektor).
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    if tol <= 0.0:
        raise ValueError(f"Toleransi tol harus positif, diterima tol={tol}.")
    if max_iter < 1:
        raise ValueError(f"max_iter minimal 1, diterima max_iter={max_iter}.")

    k1 = f(t, y)
    y_curr = y + h * k1
    n_iter = 0

    for j in range(1, max_iter + 1):
        k2 = f(t + h, y_curr)
        y_next = y + 0.5 * h * (k1 + k2)
        n_iter = j
        if abs(y_next - y_curr) < tol:
            return y_next, n_iter
        y_curr = y_next

    return y_curr, n_iter


def solve_ode_euler(
    f: ScalarODE, t0: float, y0: float, t_end: float, h: float
) -> Tuple[List[float], List[float]]:
    """Menyelesaikan PDB skalar y' = f(t, y) dengan Metode Euler Eksplisit."""
    ts = _build_time_grid(t0, t_end, h)
    ys = [float(y0)]
    y = float(y0)

    for i in range(len(ts) - 1):
        h_curr = ts[i + 1] - ts[i]
        y = euler_explicit_step(f, ts[i], y, h_curr)
        ys.append(y)
    return ts, ys


def solve_ode_heun(
    f: ScalarODE, t0: float, y0: float, t_end: float, h: float
) -> Tuple[List[float], List[float]]:
    """Menyelesaikan PDB skalar y' = f(t, y) dengan Metode Heun standar (1-korektor)."""
    ts = _build_time_grid(t0, t_end, h)
    ys = [float(y0)]
    y = float(y0)

    for i in range(len(ts) - 1):
        h_curr = ts[i + 1] - ts[i]
        y = heun_scalar_step(f, ts[i], y, h_curr)
        ys.append(y)
    return ts, ys


def solve_ode_heun_iterative(
    f: ScalarODE,
    t0: float,
    y0: float,
    t_end: float,
    h: float,
    tol: float = 1e-10,
    max_iter: int = 50,
) -> Tuple[List[float], List[float], List[int]]:
    """Menyelesaikan PDB skalar y' = f(t, y) dengan Metode Heun Iteratif."""
    ts = _build_time_grid(t0, t_end, h)
    ys = [float(y0)]
    iters: List[int] = []
    y = float(y0)

    for i in range(len(ts) - 1):
        h_curr = ts[i + 1] - ts[i]
        y, n_iter = heun_iterative_step(f, ts[i], y, h_curr, tol=tol, max_iter=max_iter)
        ys.append(y)
        iters.append(n_iter)
    return ts, ys, iters


def euler_system_step(
    f_sys: VectorODE, t: float, y: Sequence[float], h: float
) -> List[float]:
    """
    Satu langkah Metode Euler Eksplisit untuk sistem PDB vektor y' = f(t, y).

    RUMUS MATEMATIS:
        y_{n+1} = y_n + h * f(t_n, y_n)
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    k1 = f_sys(t, y)
    return [float(y[i]) + h * float(k1[i]) for i in range(len(y))]


def heun_system_step(
    f_sys: VectorODE, t: float, y: Sequence[float], h: float
) -> List[float]:
    """
    Satu langkah Metode Heun untuk sistem PDB vektor y' = f(t, y).

    RUMUS MATEMATIS:
        k_1 = f(t_n, y_n)
        y_pred = y_n + h * k_1
        k_2 = f(t_n + h, y_pred)
        y_{n+1} = y_n + (h / 2) * (k_1 + k_2)
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    dim = len(y)
    # Prediktor vektor
    k1 = f_sys(t, y)
    y_pred = [float(y[i]) + h * float(k1[i]) for i in range(dim)]
    # Korektor vektor
    k2 = f_sys(t + h, y_pred)
    return [float(y[i]) + 0.5 * h * (float(k1[i]) + float(k2[i])) for i in range(dim)]


def heun_system_iterative_step(
    f_sys: VectorODE,
    t: float,
    y: Sequence[float],
    h: float,
    tol: float = 1e-10,
    max_iter: int = 50,
) -> Tuple[List[float], int]:
    """
    Satu langkah Metode Heun Iteratif untuk sistem PDB vektor y' = f(t, y).

    Kriteria konvergensi memakai norma tak-hingga:
        max_i |y^{(j+1)}_i - y^{(j)}_i| < tol
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    if tol <= 0.0:
        raise ValueError(f"Toleransi tol harus positif, diterima tol={tol}.")
    if max_iter < 1:
        raise ValueError(f"max_iter minimal 1, diterima max_iter={max_iter}.")

    dim = len(y)
    y_base = [float(v) for v in y]
    k1 = [float(v) for v in f_sys(t, y_base)]
    y_curr = [y_base[i] + h * k1[i] for i in range(dim)]
    n_iter = 0

    for j in range(1, max_iter + 1):
        k2 = [float(v) for v in f_sys(t + h, y_curr)]
        y_next = [y_base[i] + 0.5 * h * (k1[i] + k2[i]) for i in range(dim)]
        n_iter = j
        max_diff = max(abs(y_next[i] - y_curr[i]) for i in range(dim))
        if max_diff < tol:
            return y_next, n_iter
        y_curr = y_next

    return y_curr, n_iter


def solve_system_euler(
    f_sys: VectorODE, t0: float, y0: Sequence[float], t_end: float, h: float
) -> Tuple[List[float], List[List[float]]]:
    """Menyelesaikan sistem PDB vektor y' = f(t, y) dengan Metode Euler Eksplisit."""
    ts = _build_time_grid(t0, t_end, h)
    y = [float(v) for v in y0]
    ys: List[List[float]] = [y.copy()]

    for i in range(len(ts) - 1):
        h_curr = ts[i + 1] - ts[i]
        y = euler_system_step(f_sys, ts[i], y, h_curr)
        ys.append(y.copy())
    return ts, ys


def solve_system_heun(
    f_sys: VectorODE, t0: float, y0: Sequence[float], t_end: float, h: float
) -> Tuple[List[float], List[List[float]]]:
    """Menyelesaikan sistem PDB vektor y' = f(t, y) dengan Metode Heun standar."""
    ts = _build_time_grid(t0, t_end, h)
    y = [float(v) for v in y0]
    ys: List[List[float]] = [y.copy()]

    for i in range(len(ts) - 1):
        h_curr = ts[i + 1] - ts[i]
        y = heun_system_step(f_sys, ts[i], y, h_curr)
        ys.append(y.copy())
    return ts, ys


def solve_system_heun_iterative(
    f_sys: VectorODE,
    t0: float,
    y0: Sequence[float],
    t_end: float,
    h: float,
    tol: float = 1e-10,
    max_iter: int = 50,
) -> Tuple[List[float], List[List[float]], List[int]]:
    """Menyelesaikan sistem PDB vektor y' = f(t, y) dengan Metode Heun Iteratif."""
    ts = _build_time_grid(t0, t_end, h)
    y = [float(v) for v in y0]
    ys: List[List[float]] = [y.copy()]
    iters: List[int] = []

    for i in range(len(ts) - 1):
        h_curr = ts[i + 1] - ts[i]
        y, n_iter = heun_system_iterative_step(
            f_sys, ts[i], y, h_curr, tol=tol, max_iter=max_iter
        )
        ys.append(y.copy())
        iters.append(n_iter)
    return ts, ys, iters


def damped_oscillator_ode(
    t: float, state: Sequence[float], m: float, k: float, b: float
) -> List[float]:
    """
    Model sistem PDB orde 1 untuk osilator harmonik teredam linear.

    RUMUS MATEMATIS:
        m * x'' + b * x' + k * x = 0
        state = [x, v]
        dx/dt = v
        dv/dt = -(b / m) * v - (k / m) * x
    """
    _validate_oscillator_params(m, k, b)
    _ = t  # Sistem otonom (tidak bergantung eksplisit pada t)
    x, v = float(state[0]), float(state[1])
    dxdt = v
    dvdt = -(b / m) * v - (k / m) * x
    return [dxdt, dvdt]


def duffing_oscillator_ode(
    t: float, state: Sequence[float], m: float, k: float, b: float, beta: float
) -> List[float]:
    """
    Model sistem PDB orde 1 untuk osilator non-linear Duffing teredam bebas.

    RUMUS MATEMATIS:
        m * x'' + b * x' + k * x + beta * x^3 = 0
        dx/dt = v
        dv/dt = -(b / m) * v - (k / m) * x - (beta / m) * x^3
    """
    _validate_oscillator_params(m, k, b)
    _ = t
    x, v = float(state[0]), float(state[1])
    dxdt = v
    dvdt = -(b / m) * v - (k / m) * x - (beta / m) * (x ** 3)
    return [dxdt, dvdt]


def classify_damping_regime(
    m: float, k: float, b: float, tol: float = 1e-12
) -> Tuple[str, float]:
    """
    Mengklasifikasikan rezim redaman osilator berdasarkan diskriminan karakteristik.

    RUMUS MATEMATIS:
        Delta = b^2 - 4 * m * k
        Delta < 0  -> 'underdamped' (teredam ringan / berosilasi)
        Delta == 0 -> 'critically_damped' (teredam kritis)
        Delta > 0  -> 'overdamped' (teredam berlebih)
    """
    _validate_oscillator_params(m, k, b)
    discriminant = b * b - 4.0 * m * k
    scale = max(1.0, 4.0 * m * k)
    if abs(discriminant) <= tol * scale:
        return "critically_damped", 0.0
    if discriminant < 0.0:
        return "underdamped", discriminant
    return "overdamped", discriminant


def exact_damped_oscillator(
    t: float, x0: float, v0: float, m: float, k: float, b: float
) -> Tuple[float, float]:
    """
    Menghitung solusi analitik eksak posisi x(t) dan kecepatan v(t) untuk osilator
    harmonik teredam pada ketiga rezim redaman.

    RUMUS MATEMATIS (gamma = b / (2*m), Delta = b^2 - 4*m*k):
    1. Underdamped (Delta < 0):
           omega_d = sqrt(k/m - gamma^2)
           x(t) = exp(-gamma*t) * (A*cos(omega_d*t) + B*sin(omega_d*t))
           A = x_0,  B = (v_0 + gamma*x_0) / omega_d
    2. Critically Damped (Delta = 0):
           x(t) = (A + B*t) * exp(-gamma*t)
           A = x_0,  B = v_0 + gamma*x_0
    3. Overdamped (Delta > 0):
           r_1 = (-b + sqrt(Delta)) / (2*m),  r_2 = (-b - sqrt(Delta)) / (2*m)
           x(t) = C_1*exp(r_1*t) + C_2*exp(r_2*t)
           C_1 = (v_0 - r_2*x_0) / (r_1 - r_2),  C_2 = (r_1*x_0 - v_0) / (r_1 - r_2)
    """
    regime, discriminant = classify_damping_regime(m, k, b)
    gamma = b / (2.0 * m)

    if regime == "underdamped":
        omega_d = math.sqrt((k / m) - gamma * gamma)
        a_coef = x0
        b_coef = (v0 + gamma * x0) / omega_d
        decay = math.exp(-gamma * t)
        cos_wt = math.cos(omega_d * t)
        sin_wt = math.sin(omega_d * t)
        x_t = decay * (a_coef * cos_wt + b_coef * sin_wt)
        v_t = decay * (
            (-gamma * a_coef + omega_d * b_coef) * cos_wt
            + (-gamma * b_coef - omega_d * a_coef) * sin_wt
        )
        return x_t, v_t

    if regime == "critically_damped":
        a_coef = x0
        b_coef = v0 + gamma * x0
        decay = math.exp(-gamma * t)
        x_t = (a_coef + b_coef * t) * decay
        v_t = (b_coef - gamma * (a_coef + b_coef * t)) * decay
        return x_t, v_t

    # Overdamped (Delta > 0)
    sqrt_delta = math.sqrt(discriminant)
    r1 = (-b + sqrt_delta) / (2.0 * m)
    r2 = (-b - sqrt_delta) / (2.0 * m)
    c1 = (v0 - r2 * x0) / (r1 - r2)
    c2 = (r1 * x0 - v0) / (r1 - r2)
    e1 = math.exp(r1 * t)
    e2 = math.exp(r2 * t)
    x_t = c1 * e1 + c2 * e2
    v_t = c1 * r1 * e1 + c2 * r2 * e2
    return x_t, v_t


def mechanical_energy(x: float, v: float, m: float, k: float, beta: float = 0.0) -> float:
    """
    Menghitung energi mekanik total sistem osilator linear (beta = 0) atau Duffing.

    RUMUS MATEMATIS:
        E(t) = (1/2) * m * v^2 + (1/2) * k * x^2 + (1/4) * beta * x^4
    """
    if m <= 0.0 or k <= 0.0:
        raise ValueError("Massa m dan konstanta pegas k harus positif.")
    return 0.5 * m * (v ** 2) + 0.5 * k * (x ** 2) + 0.25 * beta * (x ** 4)


def compute_error_metrics(
    y_true: Sequence[float], y_pred: Sequence[float], rel_eps: float = 1e-12
) -> Dict[str, float]:
    """
    Menghitung metrik galat standar (MAE, RMSE, max absolute error, relative error).

    RUMUS MATEMATIS:
        e_i = |y_true_i - y_pred_i|
        MAE = (1/N) * sum(e_i)
        RMSE = sqrt((1/N) * sum(e_i^2))
        MaxAbsError = max_i(e_i)
        RelError_i(%) = (e_i / |y_true_i|) * 100  untuk |y_true_i| > rel_eps
    """
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Panjang y_true dan y_pred harus sama dan tidak kosong.")

    n = len(y_true)
    abs_errors = [abs(float(yt) - float(yp)) for yt, yp in zip(y_true, y_pred)]
    mae = sum(abs_errors) / n
    rmse = math.sqrt(sum(e * e for e in abs_errors) / n)
    max_abs = max(abs_errors)

    rel_errors = [
        (abs(float(yt) - float(yp)) / abs(float(yt))) * 100.0
        for yt, yp in zip(y_true, y_pred)
        if abs(float(yt)) > rel_eps
    ]
    mean_rel = sum(rel_errors) / len(rel_errors) if rel_errors else 0.0
    max_rel = max(rel_errors) if rel_errors else 0.0

    return {
        "mae": mae,
        "rmse": rmse,
        "max_abs_error": max_abs,
        "mean_rel_error_pct": mean_rel,
        "max_rel_error_pct": max_rel,
    }


def estimate_convergence_order(
    hs: Sequence[float], errors: Sequence[float]
) -> Dict[str, object]:
    """
    Mengestimasi orde konvergensi empiris p dari pasangan ukuran langkah h dan galat E(h).

    RUMUS MATEMATIS:
        E(h) ~= C * h^p
        p_i = ln(E_i / E_{i+1}) / ln(h_i / h_{i+1})
        Slope log-log global dihitung dengan regresi linear ln(E) terhadap ln(h).
    """
    if len(hs) < 2 or len(hs) != len(errors):
        raise ValueError("Butuh minimal 2 pasang (h, error) dengan panjang yang sama.")
    if any(h <= 0.0 for h in hs) or any(e <= 0.0 for e in errors):
        raise ValueError("Semua nilai h dan error harus bernilai positif.")

    pairwise_orders: List[float] = []
    for i in range(len(hs) - 1):
        ratio_e = math.log(errors[i] / errors[i + 1])
        ratio_h = math.log(hs[i] / hs[i + 1])
        pairwise_orders.append(ratio_e / ratio_h)

    # Regresi linear pada ruang log-log untuk estimasi slope global p
    log_h = [math.log(h) for h in hs]
    log_e = [math.log(e) for e in errors]
    mean_x = sum(log_h) / len(log_h)
    mean_y = sum(log_e) / len(log_e)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(log_h, log_e))
    den = sum((x - mean_x) ** 2 for x in log_h)
    slope = num / den if den > 0.0 else pairwise_orders[-1]

    return {
        "pairwise_orders": pairwise_orders,
        "mean_order": sum(pairwise_orders) / len(pairwise_orders),
        "loglog_slope": slope,
    }
