"""
Pustaka Matematika Inti untuk Metode Euler pada Persamaan Diferensial Biasa (Python Murni).

Modul ini menyediakan implementasi solver numerik keluarga Metode Euler untuk masalah
nilai awal (Initial Value Problem / IVP) Persamaan Diferensial Biasa (PDB) skalar
maupun sistem vektor, beserta fungsi analisis stabilitas, metrik galat, dan estimasi
orde konvergensi empiris tanpa ketergantungan pustaka eksternal.

RUMUS MATEMATIS UTAMA:
- Masalah Nilai Awal (IVP)    : dy/dx = f(x, y),   y(x_0) = y_0
- Euler Eksplisit (Forward)   : y_{n+1} = y_n + h * f(x_n, y_n)
                                Galat pemotongan lokal O(h^2), galat global O(h)
                                Syarat stabilitas linear (y' = lambda*y): |1 + h*lambda| <= 1
- Euler Implisit (Backward)   : y_{n+1} = y_n + h * f(x_{n+1}, y_{n+1})
                                Diselesaikan via Newton-Raphson pada g(u) = u - y_n - h*f(x_{n+1}, u) = 0
                                Stabil tanpa syarat (A-stable) untuk Re(lambda) < 0
- Sistem PDB Vektor Eksplisit : y_{n+1} = y_n + h * f(x_n, y_n),   y in R^d
- Euler Semi-Implisit         : p_{n+1} = p_n + h * f_p(t_n, q_n)
  (Symplectic Euler)            q_{n+1} = q_n + h * f_q(t_n, p_{n+1})
                                Menjaga konservasi energi mekanik tetap terbatas (symplectic)
- Orde Konvergensi Empiris    : ln E(h) ≈ ln C + p * ln(h)   (regresi log-log)
"""

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple


# ============================================================================
# 1. VALIDASI INPUT INTERNAL
# ============================================================================

def _validate_step_size(h: float) -> None:
    """Memastikan ukuran langkah h bernilai positif dan berhingga."""
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"Ukuran langkah h harus positif dan berhingga, diterima: {h}.")


def _validate_interval(x0: float, x_end: float) -> None:
    """Memastikan ujung akhir integrasi x_end lebih besar daripada x0."""
    if x_end <= x0:
        raise ValueError(f"Batas akhir x_end ({x_end}) harus lebih besar dari x0 ({x0}).")


# ============================================================================
# 2. LANGKAH TUNGGAL METODE EULER (SKALAR)
# ============================================================================

def euler_explicit_step(f: Callable[[float, float], float], x: float, y: float, h: float) -> float:
    """
    Melakukan satu langkah integrasi Metode Euler Eksplisit (Forward Euler).

    RUMUS MATEMATIS:
        y_{n+1} = y_n + h * f(x_n, y_n)
        - Galat pemotongan lokal  : O(h^2)
        - Galat pemotongan global : O(h)
        - Batas stabilitas linear : |1 + h * lambda| <= 1  (untuk y' = lambda * y)
    """
    _validate_step_size(h)
    # Rumus Forward Euler: y_{n+1} = y_n + h * f(x_n, y_n)
    return float(y + h * f(x, y))


def euler_backward_step(
    f: Callable[[float, float], float],
    x: float,
    y: float,
    h: float,
    df_dy: Optional[Callable[[float, float], float]] = None,
    max_iter: int = 30,
    tol: float = 1e-10,
) -> float:
    """
    Melakukan satu langkah integrasi Metode Euler Implisit (Backward Euler)
    menggunakan iterasi Newton-Raphson pada setiap langkah waktu.

    RUMUS MATEMATIS:
        Persamaan implisit : y_{n+1} = y_n + h * f(x_{n+1}, y_{n+1})
        Fungsi residu      : g(u) = u - y_n - h * f(x_{n+1}, u) = 0
        Turunan residu     : g'(u) = 1 - h * (df / dy)(x_{n+1}, u)
        Iterasi Newton     : u^(k+1) = u^(k) - g(u^(k)) / g'(u^(k))
        Stabilitas linear  : |R(h*lambda)| = |1 / (1 - h*lambda)| <= 1  untuk semua Re(lambda) <= 0 (A-stable)
    """
    _validate_step_size(h)
    if max_iter < 1:
        raise ValueError(f"max_iter harus >= 1, diterima: {max_iter}.")
    if tol <= 0.0:
        raise ValueError(f"Toleransi tol harus positif (> 0), diterima: {tol}.")

    x_next = x + h
    # Tebakan awal Newton memakai satu langkah prediktor Euler Eksplisit
    y_next = y + h * f(x, y)
    eps = 1e-6

    for _ in range(max_iter):
        # Residu persamaan implisit: g(y_{n+1}) = y_{n+1} - y_n - h * f(x_{n+1}, y_{n+1})
        g = y_next - y - h * f(x_next, y_next)
        if abs(g) < tol:
            break
        if df_dy is not None:
            slope_y = df_dy(x_next, y_next)
        else:
            # Aproksimasi beda hingga pusat df/dy
            slope_y = (f(x_next, y_next + eps) - f(x_next, y_next - eps)) / (2.0 * eps)
        # Turunan residu: g'(y_{n+1}) = 1 - h * df/dy
        dg = 1.0 - h * slope_y
        if abs(dg) < 1e-12:
            break
        # Pembaruan Newton-Raphson: u_{k+1} = u_k - g(u_k) / g'(u_k)
        y_next -= g / dg

    return float(y_next)


def euler_modified_step(f: Callable[[float, float], float], x: float, y: float, h: float) -> float:
    """
    Melakukan satu langkah Metode Euler Termodifikasi (prediktor-korektor orde 2).

    Catatan: Fungsi ini dipertahankan untuk kompatibilitas dan pembanding ringan.
    Pembahasan mendalam mengenai metode prediktor-korektor orde kedua (Heun Method)
    disajikan secara khusus pada folder materi `3_Heun Method`.

    RUMUS MATEMATIS:
        k_1     = f(x_n, y_n)
        k_2     = f(x_n + h, y_n + h * k_1)
        y_{n+1} = y_n + (h / 2) * (k_1 + k_2)   [galat global O(h^2)]
    """
    _validate_step_size(h)
    k1 = f(x, y)
    k2 = f(x + h, y + h * k1)
    # Rumus rata-rata kemiringan awal dan ujung langkah
    return float(y + 0.5 * h * (k1 + k2))


def euler_amplification_factor(h: float, lam: complex, method: str = "explicit") -> complex:
    """
    Menghitung faktor amplifikasi stabilitas R(z) pada persamaan uji Dahlquist y' = lambda * y
    dengan z = h * lambda.

    RUMUS MATEMATIS:
        - Explicit Euler : R(z) = 1 + z             (stabil jika |1 + z| <= 1)
        - Backward Euler : R(z) = 1 / (1 - z)       (A-stable untuk semua Re(z) <= 0)
        - Modified Euler : R(z) = 1 + z + 0.5 * z^2
    """
    _validate_step_size(h)
    z = h * lam
    m_key = method.lower()
    if m_key == "explicit":
        return 1.0 + z
    if m_key == "backward":
        if abs(1.0 - z) < 1e-15:
            raise ValueError("Singularity pada 1 - h*lambda = 0 untuk Backward Euler.")
        return 1.0 / (1.0 - z)
    if m_key == "modified":
        return 1.0 + z + 0.5 * (z ** 2)
    raise ValueError(f"Metode tidak dikenal: '{method}'.")


# ============================================================================
# 3. SOLVER PDB SKALAR DAN SISTEM PDB VEKTOR
# ============================================================================

def solve_ode_euler(
    f: Callable[[float, float], float],
    x0: float,
    y0: float,
    x_end: float,
    h: float,
    method: str = "explicit",
    df_dy: Optional[Callable[[float, float], float]] = None,
) -> Tuple[List[float], List[float]]:
    """
    Menyelesaikan PDB skalar dy/dx = f(x, y) pada interval [x0, x_end] dengan y(x0) = y0.

    Parameter method mendukung:
        - 'explicit' : Forward Euler (orde 1, stabil bersyarat |1 + h*lambda| <= 1)
        - 'backward' : Backward Euler implisit via Newton-Raphson (orde 1, A-stable)
        - 'modified' : Euler Termodifikasi (pembanding ringan orde 2; detail di 3_Heun Method)

    RUMUS MATEMATIS:
        x_{n+1} = x_n + h_n,   y_{n+1} = StepMethod(f, x_n, y_n, h_n)
    """
    _validate_step_size(h)
    _validate_interval(x0, x_end)

    m_key = method.lower()
    if m_key not in ("explicit", "backward", "modified"):
        raise ValueError(f"Metode tidak dikenal: '{method}'. Pilih 'explicit', 'backward', atau 'modified'.")

    n_steps = max(1, int(math.ceil((x_end - x0) / h - 1e-12)))
    xs: List[float] = [float(x0)]
    ys: List[float] = [float(y0)]
    x = float(x0)
    y = float(y0)

    for _ in range(n_steps):
        h_curr = min(h, x_end - x)
        if m_key == "explicit":
            y = euler_explicit_step(f, x, y, h_curr)
        elif m_key == "backward":
            y = euler_backward_step(f, x, y, h_curr, df_dy=df_dy)
        else:
            y = euler_modified_step(f, x, y, h_curr)
        x = x + h_curr
        xs.append(x)
        ys.append(y)

    return xs, ys


def solve_system_euler(
    f_sys: Callable[[float, Sequence[float]], Sequence[float]],
    x0: float,
    y0: Sequence[float],
    x_end: float,
    h: float,
    modified: bool = False,
) -> Tuple[List[float], List[List[float]]]:
    """
    Menyelesaikan sistem PDB vektor orde-1: dy/dx = f(x, y), y(x0) = y0 in R^d.

    RUMUS MATEMATIS:
        Eksplisit : y_{n+1} = y_n + h * f(x_n, y_n)
        Modified  : k_1 = f(x_n, y_n),  k_2 = f(x_n + h, y_n + h * k_1)
                    y_{n+1} = y_n + (h / 2) * (k_1 + k_2)
    """
    _validate_step_size(h)
    _validate_interval(x0, x_end)
    if not y0:
        raise ValueError("Vektor kondisi awal y0 tidak boleh kosong.")

    n_steps = max(1, int(math.ceil((x_end - x0) / h - 1e-12)))
    xs: List[float] = [float(x0)]
    y = [float(val) for val in y0]
    ys: List[List[float]] = [y.copy()]
    x = float(x0)
    dim = len(y)

    for _ in range(n_steps):
        h_curr = min(h, x_end - x)
        k1 = f_sys(x, y)
        if len(k1) != dim:
            raise ValueError(f"Dimensi keluaran f_sys ({len(k1)}) != dimensi y ({dim}).")
        if modified:
            y_pred = [y[i] + h_curr * k1[i] for i in range(dim)]
            k2 = f_sys(x + h_curr, y_pred)
            y = [y[i] + 0.5 * h_curr * (k1[i] + k2[i]) for i in range(dim)]
        else:
            # Rumus sistem Euler Eksplisit: y_{n+1} = y_n + h * f(x_n, y_n)
            y = [y[i] + h_curr * k1[i] for i in range(dim)]
        x = x + h_curr
        xs.append(x)
        ys.append(y)

    return xs, ys


def solve_symplectic_euler(
    f_pos: Callable[[float, float], float],
    f_vel: Callable[[float, float], float],
    t0: float,
    q0: float,
    p0: float,
    t_end: float,
    h: float,
) -> Tuple[List[float], List[List[float]]]:
    """
    Menyelesaikan sistem mekanik / Hamiltonian 2D terpisah (q' = f_pos(t, p), p' = f_vel(t, q))
    menggunakan Metode Euler Semi-Implisit (Symplectic Euler) untuk menjaga kestabilan energi.

    RUMUS MATEMATIS:
        p_{n+1} = p_n + h * f_vel(t_n, q_n)        (pembaruan momentum/kecepatan eksplisit)
        q_{n+1} = q_n + h * f_pos(t_n, p_{n+1})    (pembaruan posisi memakai p_{n+1} terbaru)
    Sifat: Melestarikan luas ruang fase (det(Jacobian) = 1) sehingga energi mekanik
    osilator harmonik berosilasi terbatas di sekitar energi sejati tanpa drift sekuler.
    """
    _validate_step_size(h)
    _validate_interval(t0, t_end)

    n_steps = max(1, int(math.ceil((t_end - t0) / h - 1e-12)))
    ts: List[float] = [float(t0)]
    q, p = float(q0), float(p0)
    states: List[List[float]] = [[q, p]]
    t = float(t0)

    for _ in range(n_steps):
        h_curr = min(h, t_end - t)
        # Langkah 1: perbarui kecepatan/momentum p terlebih dahulu
        p = p + h_curr * f_vel(t, q)
        # Langkah 2: perbarui posisi q menggunakan p_{n+1} yang baru
        q = q + h_curr * f_pos(t, p)
        t = t + h_curr
        ts.append(t)
        states.append([q, p])

    return ts, states


# ============================================================================
# 4. METRIK GALAT DAN ESTIMASI ORDE KONVERGENSI
# ============================================================================

def compute_error_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    """
    Menghitung metrik galat numerik antara solusi analitik (y_true) dan solusi numerik (y_pred).

    RUMUS MATEMATIS:
        MAE         = (1 / N) * sum_{i=1}^{N} |y_true_i - y_pred_i|
        RMSE        = sqrt((1 / N) * sum_{i=1}^{N} (y_true_i - y_pred_i)^2)
        max_error   = max_i |y_true_i - y_pred_i|
        final_error = |y_true_N - y_pred_N|
    """
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError(
            f"y_true ({len(y_true)}) dan y_pred ({len(y_pred)}) harus tidak kosong dan sama panjang."
        )
    errs = [abs(a - b) for a, b in zip(y_true, y_pred)]
    n = len(errs)
    return {
        "mae": sum(errs) / n,
        "rmse": math.sqrt(sum(e * e for e in errs) / n),
        "max_error": max(errs),
        "final_error": errs[-1],
    }


def estimate_convergence_order(hs: Sequence[float], errors: Sequence[float]) -> float:
    """
    Mengestimasi orde konvergensi empiris p dari pasangan (h_i, E_i) memakai regresi linear log-log.

    RUMUS MATEMATIS:
        E(h) ≈ C * h^p  ==>  ln(E(h)) ≈ ln(C) + p * ln(h)
        p = sum[(u_i - u_bar) * (v_i - v_bar)] / sum[(u_i - u_bar)^2]
        dengan u_i = ln(h_i), v_i = ln(E_i)
    """
    if len(hs) != len(errors):
        raise ValueError(f"Panjang hs ({len(hs)}) != panjang errors ({len(errors)}).")
    pairs = [(math.log(h), math.log(e)) for h, e in zip(hs, errors) if h > 0.0 and e > 1e-15]
    if len(pairs) < 2:
        return float("nan")
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    # Gradien garis regresi log-log = orde konvergensi p
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-15 else float("nan")
