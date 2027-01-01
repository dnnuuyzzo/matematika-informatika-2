"""
Library Matematis Mandiri: Metode Runge-Kutta Orde 4 (RK4) dan Pembanding Orde 1-3.

Modul ini menyediakan implementasi numerik murni (tanpa SciPy) untuk menyelesaikan
Persamaan Diferensial Biasa (PDB) skalar dan sistem PDB vektor menggunakan Metode
Runge-Kutta Orde 4 (RK4) klasik serta metode pembanding Euler (Orde 1), RK2 Heun
(Orde 2), dan RK3 Klasik (Orde 3). Modul ini juga dilengkapi model dinamika gerak
proyektil / lintasan peluru 2D pada medan gravitasi ideal maupun dengan hambatan
udara kuadratik non-linear, solusi analitik eksak gerak parabola ideal, deteksi
tumbukan tanah dan titik puncak berpresisi tinggi, metrik galat, serta estimasi
orde konvergensi empiris.

RUMUS MATEMATIS:
1. Metode Runge-Kutta Orde 4 (RK4 Klasik, galat lokal O(h^5), global O(h^4)):
       k_1 = f(t_n, y_n)
       k_2 = f(t_n + h/2, y_n + (h/2) * k_1)
       k_3 = f(t_n + h/2, y_n + (h/2) * k_2)
       k_4 = f(t_n + h,   y_n + h * k_3)
       y_{n+1} = y_n + (h / 6) * (k_1 + 2*k_2 + 2*k_3 + k_4)

2. Metode Pembanding (untuk studi orde konvergensi):
   - Euler Eksplisit (Orde 1):
       y_{n+1} = y_n + h * f(t_n, y_n)
   - RK2 Heun (Orde 2):
       k_1 = f(t_n, y_n),   k_2 = f(t_n + h, y_n + h * k_1)
       y_{n+1} = y_n + (h / 2) * (k_1 + k_2)
   - RK3 Klasik Kutta (Orde 3):
       k_1 = f(t_n, y_n)
       k_2 = f(t_n + h/2, y_n + (h/2) * k_1)
       k_3 = f(t_n + h,   y_n - h * k_1 + 2 * h * k_2)
       y_{n+1} = y_n + (h / 6) * (k_1 + 4*k_2 + k_3)

3. Sistem PDB Lintasan Peluru 2D dengan Vektor Keadaan y = [x, y, v_x, v_y]^T:
   - Medan Gravitasi Ideal (c_d / m = 0):
       dx/dt = v_x,   dy/dt = v_y,   dv_x/dt = 0,   dv_y/dt = -g
     Solusi analitik eksak dari (0, 0) dengan kecepatan awal v_0 dan sudut theta:
       R     = (v_0^2 * sin(2 * theta)) / g
       H_max = (v_0^2 * sin^2(theta)) / (2 * g)
       T     = (2 * v_0 * sin(theta)) / g
   - Medan Gravitasi + Hambatan Udara Kuadratik Non-Linear (v = sqrt(v_x^2 + v_y^2)):
       dx/dt   = v_x
       dy/dt   = v_y
       dv_x/dt = -(c_d / m) * v * v_x
       dv_y/dt = -g - (c_d / m) * v * v_y
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence, Tuple


ScalarODE = Callable[[float, float], float]
VectorODE = Callable[[float, Sequence[float]], List[float]]

METHOD_STAGES: Dict[str, int] = {
    "euler": 1,
    "rk2": 2,
    "rk3": 3,
    "rk4": 4,
}


def _validate_interval(t0: float, t_end: float, h: float) -> None:
    """Memvalidasi parameter interval integrasi dan ukuran langkah h."""
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    if t_end <= t0:
        raise ValueError(
            f"Batas akhir t_end harus lebih besar dari t0, diterima t0={t0}, t_end={t_end}."
        )


def _validate_method(method: str) -> str:
    """Memvalidasi nama metode integrasi yang didukung."""
    key = method.lower()
    if key not in METHOD_STAGES:
        raise ValueError(
            f"Metode '{method}' tidak dikenal. Pilihan valid: {list(METHOD_STAGES.keys())}."
        )
    return key


def _build_grid(x0: float, x_end: float, h: float) -> List[float]:
    """Menyusun grid variabel bebas dari x0 sampai x_end dengan langkah h."""
    _validate_interval(x0, x_end, h)
    n_steps = max(1, int(math.ceil((x_end - x0) / h - 1e-12)))
    grid = [float(x0)]
    for i in range(1, n_steps):
        grid.append(x0 + i * h)
    grid.append(float(x_end))
    return grid


# ==============================================================================
# 1. SOLVER SKALAR (EULER, RK2, RK3, RK4)
# ==============================================================================
def euler_scalar_step(f: ScalarODE, x: float, y: float, h: float) -> float:
    """
    Satu langkah Metode Euler Eksplisit (Orde 1).

    RUMUS MATEMATIS:
        y_{n+1} = y_n + h * f(x_n, y_n)
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    return y + h * f(x, y)


def rk2_scalar_step(f: ScalarODE, x: float, y: float, h: float) -> float:
    """
    Satu langkah Metode RK2 Heun (Orde 2).

    RUMUS MATEMATIS:
        k_1 = f(x_n, y_n)
        k_2 = f(x_n + h, y_n + h * k_1)
        y_{n+1} = y_n + (h / 2) * (k_1 + k_2)
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    k1 = f(x, y)
    k2 = f(x + h, y + h * k1)
    return y + 0.5 * h * (k1 + k2)


def rk3_scalar_step(f: ScalarODE, x: float, y: float, h: float) -> float:
    """
    Satu langkah Metode Runge-Kutta Orde 3 Klasik Kutta (Orde 3).

    RUMUS MATEMATIS:
        k_1 = f(x_n, y_n)
        k_2 = f(x_n + h/2, y_n + (h/2) * k_1)
        k_3 = f(x_n + h,   y_n - h * k_1 + 2 * h * k_2)
        y_{n+1} = y_n + (h / 6) * (k_1 + 4 * k_2 + k_3)
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    k1 = f(x, y)
    k2 = f(x + 0.5 * h, y + 0.5 * h * k1)
    k3 = f(x + h, y - h * k1 + 2.0 * h * k2)
    return y + (h / 6.0) * (k1 + 4.0 * k2 + k3)


def rk4_scalar_step(f: ScalarODE, x: float, y: float, h: float) -> float:
    """
    Satu langkah Metode Runge-Kutta Orde 4 Klasik (Orde 4).

    RUMUS MATEMATIS:
        k_1 = f(x_n, y_n)
        k_2 = f(x_n + h/2, y_n + (h/2) * k_1)
        k_3 = f(x_n + h/2, y_n + (h/2) * k_2)
        k_4 = f(x_n + h,   y_n + h * k_3)
        y_{n+1} = y_n + (h / 6) * (k_1 + 2*k_2 + 2*k_3 + k_4)
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    k1 = f(x, y)
    k2 = f(x + 0.5 * h, y + 0.5 * h * k1)
    k3 = f(x + 0.5 * h, y + 0.5 * h * k2)
    k4 = f(x + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def solve_ode_scalar(
    f: ScalarODE,
    x0: float,
    y0: float,
    x_end: float,
    h: float,
    method: str = "rk4",
) -> Tuple[List[float], List[float]]:
    """Menyelesaikan PDB skalar y' = f(x, y) dengan metode pilihan (euler/rk2/rk3/rk4)."""
    key = _validate_method(method)
    step_map = {
        "euler": euler_scalar_step,
        "rk2": rk2_scalar_step,
        "rk3": rk3_scalar_step,
        "rk4": rk4_scalar_step,
    }
    step_fn = step_map[key]
    xs = _build_grid(x0, x_end, h)
    ys = [float(y0)]
    y = float(y0)

    for i in range(len(xs) - 1):
        h_curr = xs[i + 1] - xs[i]
        y = step_fn(f, xs[i], y, h_curr)
        ys.append(y)
    return xs, ys


# ==============================================================================
# 2. SOLVER SISTEM PDB VEKTOR y' = f(t, y)
# ==============================================================================
def euler_system_step(
    f_sys: VectorODE, t: float, y: Sequence[float], h: float
) -> List[float]:
    """Satu langkah Metode Euler Eksplisit untuk sistem PDB vektor."""
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    k1 = f_sys(t, y)
    return [float(y[i]) + h * float(k1[i]) for i in range(len(y))]


def rk2_system_step(
    f_sys: VectorODE, t: float, y: Sequence[float], h: float
) -> List[float]:
    """Satu langkah Metode RK2 Heun untuk sistem PDB vektor."""
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    dim = len(y)
    k1 = f_sys(t, y)
    y_pred = [float(y[i]) + h * float(k1[i]) for i in range(dim)]
    k2 = f_sys(t + h, y_pred)
    return [float(y[i]) + 0.5 * h * (float(k1[i]) + float(k2[i])) for i in range(dim)]


def rk3_system_step(
    f_sys: VectorODE, t: float, y: Sequence[float], h: float
) -> List[float]:
    """Satu langkah Metode RK3 Klasik Kutta untuk sistem PDB vektor."""
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    dim = len(y)
    k1 = f_sys(t, y)
    y2 = [float(y[i]) + 0.5 * h * float(k1[i]) for i in range(dim)]
    k2 = f_sys(t + 0.5 * h, y2)
    y3 = [float(y[i]) - h * float(k1[i]) + 2.0 * h * float(k2[i]) for i in range(dim)]
    k3 = f_sys(t + h, y3)
    return [
        float(y[i]) + (h / 6.0) * (float(k1[i]) + 4.0 * float(k2[i]) + float(k3[i]))
        for i in range(dim)
    ]


def rk4_system_step(
    f_sys: VectorODE, t: float, y: Sequence[float], h: float
) -> List[float]:
    """
    Satu langkah Metode Runge-Kutta Orde 4 (RK4) untuk sistem PDB vektor y' = f(t, y).

    RUMUS MATEMATIS:
        k_1 = f(t_n, y_n)
        k_2 = f(t_n + h/2, y_n + (h/2) * k_1)
        k_3 = f(t_n + h/2, y_n + (h/2) * k_2)
        k_4 = f(t_n + h,   y_n + h * k_3)
        y_{n+1} = y_n + (h / 6) * (k_1 + 2*k_2 + 2*k_3 + k_4)
    """
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    dim = len(y)
    k1 = f_sys(t, y)
    y2 = [float(y[i]) + 0.5 * h * float(k1[i]) for i in range(dim)]
    k2 = f_sys(t + 0.5 * h, y2)
    y3 = [float(y[i]) + 0.5 * h * float(k2[i]) for i in range(dim)]
    k3 = f_sys(t + 0.5 * h, y3)
    y4 = [float(y[i]) + h * float(k3[i]) for i in range(dim)]
    k4 = f_sys(t + h, y4)
    return [
        float(y[i])
        + (h / 6.0)
        * (float(k1[i]) + 2.0 * float(k2[i]) + 2.0 * float(k3[i]) + float(k4[i]))
        for i in range(dim)
    ]


def _get_system_step(method: str):
    """Mengembalikan fungsi langkah vektor sesuai nama metode."""
    key = _validate_method(method)
    return {
        "euler": euler_system_step,
        "rk2": rk2_system_step,
        "rk3": rk3_system_step,
        "rk4": rk4_system_step,
    }[key]


def solve_system_ode(
    f_sys: VectorODE,
    t0: float,
    y0: Sequence[float],
    t_end: float,
    h: float,
    method: str = "rk4",
) -> Tuple[List[float], List[List[float]]]:
    """Menyelesaikan sistem PDB vektor y' = f(t, y) pada [t0, t_end] dengan langkah h."""
    step_fn = _get_system_step(method)
    ts = _build_grid(t0, t_end, h)
    y = [float(v) for v in y0]
    ys: List[List[float]] = [y.copy()]

    for i in range(len(ts) - 1):
        h_curr = ts[i + 1] - ts[i]
        y = step_fn(f_sys, ts[i], y, h_curr)
        ys.append(y.copy())
    return ts, ys


# ==============================================================================
# 3. MODEL FISIS LINTASAN PELURU 2D (IDEAL & HAMBATAN UDARA NON-LINEAR)
# ==============================================================================
def projectile_ode(
    t: float, state: Sequence[float], g: float = 9.8, drag_over_m: float = 0.0
) -> List[float]:
    """
    Model sistem PDB gerak proyektil 2D dengan gravitasi konstan dan hambatan udara kuadratik.

    RUMUS MATEMATIS (state = [x, y, v_x, v_y]):
        v = sqrt(v_x^2 + v_y^2)
        dx/dt   = v_x
        dy/dt   = v_y
        dv_x/dt = -(c_d / m) * v * v_x
        dv_y/dt = -g - (c_d / m) * v * v_y
    """
    if g <= 0.0:
        raise ValueError(f"Percepatan gravitasi g harus positif, diterima g={g}.")
    if drag_over_m < 0.0:
        raise ValueError(
            f"Koefisien hambatan c_d/m tidak boleh negatif, diterima drag_over_m={drag_over_m}."
        )
    _ = t
    _, _, vx, vy = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    if drag_over_m == 0.0:
        return [vx, vy, 0.0, -g]
    speed = math.hypot(vx, vy)
    ax = -drag_over_m * speed * vx
    ay = -g - drag_over_m * speed * vy
    return [vx, vy, ax, ay]


def exact_projectile_metrics(
    v0: float, angle_deg: float, g: float = 9.8
) -> Dict[str, float]:
    """
    Menghitung metrik analitik eksak lintasan peluru di medan gravitasi ideal (tanpa hambatan).

    RUMUS MATEMATIS:
        theta = radians(angle_deg)
        v_x0  = v_0 * cos(theta),   v_y0 = v_0 * sin(theta)
        R     = (v_0^2 * sin(2 * theta)) / g
        H_max = (v_0^2 * sin^2(theta)) / (2 * g)
        T     = (2 * v_0 * sin(theta)) / g
    """
    if v0 <= 0.0:
        raise ValueError(f"Kecepatan awal v0 harus positif, diterima v0={v0}.")
    if not (0.0 < angle_deg < 90.0):
        raise ValueError(
            f"Sudut peluncuran harus pada interval (0, 90) derajat, diterima {angle_deg}."
        )
    if g <= 0.0:
        raise ValueError(f"Percepatan gravitasi g harus positif, diterima g={g}.")

    theta = math.radians(angle_deg)
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    return {
        "vx0": v0 * cos_t,
        "vy0": v0 * sin_t,
        "range_m": (v0 * v0 * math.sin(2.0 * theta)) / g,
        "max_height_m": (v0 * v0 * sin_t * sin_t) / (2.0 * g),
        "flight_time_s": (2.0 * v0 * sin_t) / g,
        "peak_time_s": (v0 * sin_t) / g,
    }


def exact_projectile_state(
    t: float, v0: float, angle_deg: float, g: float = 9.8
) -> List[float]:
    """
    Menghitung vektor keadaan analitik eksak [x(t), y(t), v_x(t), v_y(t)] pada medan ideal.

    RUMUS MATEMATIS:
        x(t)   = (v_0 * cos(theta)) * t
        y(t)   = (v_0 * sin(theta)) * t - (1/2) * g * t^2
        v_x(t) = v_0 * cos(theta)
        v_y(t) = v_0 * sin(theta) - g * t
    """
    theta = math.radians(angle_deg)
    vx0 = v0 * math.cos(theta)
    vy0 = v0 * math.sin(theta)
    return [vx0 * t, vy0 * t - 0.5 * g * t * t, vx0, vy0 - g * t]


def _refine_event_root(
    step_fn,
    f_sys: VectorODE,
    t_left: float,
    state_left: List[float],
    h_full: float,
    state_right: List[float],
    component_idx: int,
    stages: int,
    tol: float = 1e-12,
    max_iter: int = 30,
) -> Tuple[float, List[float], int]:
    """
    Mencari langkah fraksional h* in (0, h_full] sehingga komponen ke-component_idx
    dari state(t_left + h*) bernilai nol menggunakan metode secant terjaga (bracketed).

    Digunakan untuk menentukan waktu dan koordinat tumbukan tanah (y = 0) serta
    titik puncak (v_y = 0) dengan ketelitian mendekati presisi mesin.
    """
    a = 0.0
    b = h_full
    fa = state_left[component_idx]
    fb = state_right[component_idx]
    extra_nfev = 0

    if abs(fb) <= tol:
        return t_left + b, state_right, extra_nfev

    h_mid = b * fa / (fa - fb) if (fa - fb) != 0.0 else 0.5 * h_full
    state_mid = state_right

    for _ in range(max_iter):
        # Jaga agar tebakan tetap berada ketat di dalam bracket [a, b]
        if not (a + 1e-14 * h_full < h_mid < b - 1e-14 * h_full):
            h_mid = 0.5 * (a + b)

        state_mid = step_fn(f_sys, t_left, state_left, h_mid)
        extra_nfev += stages
        f_mid = state_mid[component_idx]

        if abs(f_mid) <= tol or (b - a) <= 1e-13 * max(1.0, h_full):
            return t_left + h_mid, state_mid, extra_nfev

        # Perbarui bracket dengan menjaga perbedaan tanda fa * fb <= 0
        if (fa > 0.0 and f_mid > 0.0) or (fa < 0.0 and f_mid < 0.0):
            a, fa = h_mid, f_mid
        else:
            b, fb = h_mid, f_mid

        # Langkah secant berikutnya di dalam bracket aktif
        denom = fa - fb
        h_mid = a + (b - a) * fa / denom if abs(denom) > 1e-15 else 0.5 * (a + b)

    return t_left + h_mid, state_mid, extra_nfev


def simulate_projectile(
    v0: float,
    angle_deg: float,
    h: float = 0.01,
    g: float = 9.8,
    drag_over_m: float = 0.0,
    method: str = "rk4",
    max_time: float = 120.0,
) -> Dict[str, object]:
    """
    Mensimulasikan lintasan peluru 2D dari (0, 0) hingga menumbuk tanah y = 0.

    Menggunakan integrasi langkah tetap (default RK4) disertai penyempurnaan
    langkah fraksional pada kejadian puncak (v_y = 0) dan tumbukan tanah (y = 0)
    agar jarak horizontal R, tinggi maksimum H_max, dan waktu tempuh T sangat presisi.
    """
    if v0 <= 0.0:
        raise ValueError(f"Kecepatan awal v0 harus positif, diterima v0={v0}.")
    if not (0.0 < angle_deg < 90.0):
        raise ValueError(
            f"Sudut peluncuran harus pada interval (0, 90) derajat, diterima {angle_deg}."
        )
    if h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif, diterima h={h}.")
    if g <= 0.0:
        raise ValueError(f"Percepatan gravitasi g harus positif, diterima g={g}.")
    if drag_over_m < 0.0:
        raise ValueError(
            f"Koefisien hambatan c_d/m tidak boleh negatif, diterima drag_over_m={drag_over_m}."
        )

    key = _validate_method(method)
    step_fn = _get_system_step(key)
    stages = METHOD_STAGES[key]

    theta = math.radians(angle_deg)
    state = [0.0, 0.0, v0 * math.cos(theta), v0 * math.sin(theta)]
    f_sys = lambda t_val, s_val: projectile_ode(t_val, s_val, g=g, drag_over_m=drag_over_m)

    ts = [0.0]
    xs = [state[0]]
    ys = [state[1]]
    vxs = [state[2]]
    vys = [state[3]]

    t = 0.0
    nfev = 0
    steps = 0
    max_height = 0.0
    t_peak = 0.0
    peak_found = False

    while t < max_time:
        next_state = step_fn(f_sys, t, state, h)
        nfev += stages
        steps += 1
        t_next = t + h

        # Deteksi titik puncak ketika komponen kecepatan vertikal berubah tanda (v_y: + -> -)
        if not peak_found and state[3] > 0.0 and next_state[3] <= 0.0:
            t_p, s_p, extra_p = _refine_event_root(
                step_fn, f_sys, t, state, h, next_state, component_idx=3, stages=stages
            )
            nfev += extra_p
            max_height = s_p[1]
            t_peak = t_p
            peak_found = True

        # Deteksi tumbukan tanah ketika ketinggian y melewati nol menuju negatif
        if next_state[1] <= 0.0 and steps > 0:
            t_hit, s_hit, extra_h = _refine_event_root(
                step_fn, f_sys, t, state, h, next_state, component_idx=1, stages=stages
            )
            nfev += extra_h
            ts.append(t_hit)
            xs.append(s_hit[0])
            ys.append(0.0)
            vxs.append(s_hit[2])
            vys.append(s_hit[3])
            if not peak_found:
                max_height = max(ys)
                t_peak = ts[ys.index(max_height)]
            impact_speed = math.hypot(s_hit[2], s_hit[3])
            return {
                "method": key,
                "t": ts,
                "x": xs,
                "y": ys,
                "vx": vxs,
                "vy": vys,
                "range_m": s_hit[0],
                "max_height_m": max_height,
                "flight_time_s": t_hit,
                "peak_time_s": t_peak,
                "impact_speed_ms": impact_speed,
                "nfev": nfev,
                "steps": steps,
            }

        ts.append(t_next)
        xs.append(next_state[0])
        ys.append(next_state[1])
        vxs.append(next_state[2])
        vys.append(next_state[3])
        state = next_state
        t = t_next

    raise RuntimeError(
        f"Peluru belum mencapai tanah dalam batas max_time={max_time} s."
    )


# ==============================================================================
# 4. METRIK GALAT & ESTIMASI ORDE KONVERGENSI
# ==============================================================================
def compute_error_metrics(
    y_true: Sequence[float], y_pred: Sequence[float], rel_eps: float = 1e-12
) -> Dict[str, float]:
    """
    Menghitung metrik galat standar (MAE, RMSE, max absolute error, max relative error %).
    """
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Panjang y_true dan y_pred harus sama dan tidak kosong.")

    n = len(y_true)
    abs_errs = [abs(float(yt) - float(yp)) for yt, yp in zip(y_true, y_pred)]
    mae = sum(abs_errs) / n
    rmse = math.sqrt(sum(e * e for e in abs_errs) / n)
    max_err = max(abs_errs)
    rel_errs = [
        (abs(float(yt) - float(yp)) / abs(float(yt))) * 100.0
        for yt, yp in zip(y_true, y_pred)
        if abs(float(yt)) > rel_eps
    ]
    max_rel = max(rel_errs) if rel_errs else 0.0
    return {
        "mae": mae,
        "rmse": rmse,
        "max_err": max_err,
        "max_rel_error_pct": max_rel,
    }


def estimate_convergence_order(
    hs: Sequence[float], errors: Sequence[float]
) -> Dict[str, object]:
    """
    Mengestimasi orde konvergensi empiris p dari ukuran langkah h dan galat E(h).

    RUMUS MATEMATIS:
        p_i = ln(E_i / E_{i+1}) / ln(h_i / h_{i+1})
    """
    if len(hs) < 2 or len(hs) != len(errors):
        raise ValueError("Butuh minimal 2 pasang (h, error) dengan panjang sama.")
    if any(h <= 0.0 for h in hs) or any(e <= 0.0 for e in errors):
        raise ValueError("Semua nilai h dan error harus bernilai positif.")

    pairwise_orders: List[float] = []
    for i in range(len(hs) - 1):
        p_val = math.log(errors[i] / errors[i + 1]) / math.log(hs[i] / hs[i + 1])
        pairwise_orders.append(p_val)

    log_h = [math.log(h) for h in hs]
    log_e = [math.log(e) for e in errors]
    mx = sum(log_h) / len(log_h)
    my = sum(log_e) / len(log_e)
    num = sum((x - mx) * (y - my) for x, y in zip(log_h, log_e))
    den = sum((x - mx) ** 2 for x in log_h)
    slope = num / den if den > 0.0 else pairwise_orders[-1]

    return {
        "pairwise_orders": pairwise_orders,
        "mean_order": sum(pairwise_orders) / len(pairwise_orders),
        "loglog_slope": slope,
    }
