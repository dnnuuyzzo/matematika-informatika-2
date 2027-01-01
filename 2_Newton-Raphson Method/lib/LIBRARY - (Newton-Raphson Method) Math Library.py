"""Pustaka Matematis Mandiri: Metode Newton-Raphson dan Analisis Suku Bunga Kredit.

Menyediakan implementasi matematis dari nol untuk pencarian akar persamaan
non-linear menggunakan Metode Newton-Raphson (turunan analitik dan numerik),
metode pembanding Bisection dan Secant, serta pemodelan suku bunga anuitas
kredit kendaraan bermotor beserta konversi ke suku bunga efektif tahunan.

RUMUS MATEMATIS:
- Iterasi Newton-Raphson:
    x_{k+1} = x_k - f(x_k) / f'(x_k),   dengan f'(x_k) != 0
- Turunan Numerik Beda Pusat:
    f'(x) ≈ (f(x + h) - f(x - h)) / (2 * h)
- Present Value Anuitas Akhir:
    PV = C * (1 - (1 + j)^(-n)) / j
- Fungsi Non-Linear Suku Bunga Bulanan j dan Turunannya:
    f(j)  = 1 - (1 + j)^(-n) - (PV / C) * j = 0
    f'(j) = n * (1 + j)^(-n - 1) - (PV / C)
- Tebakan Awal Suku Bunga Bulanan:
    j_0 = (1 - (PV / (n * C))^2) / (PV / C)
- Konversi Bunga Bulanan j ke Bunga Efektif Tahunan i:
    i = (1 + j)^12 - 1
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple


def numerical_derivative(f: Callable[[float], float], x: float, h: float = 1e-6) -> float:
    """Menghitung turunan pertama secara numerik menggunakan beda pusat."""
    if h <= 0.0:
        raise ValueError("Ukuran langkah h harus bernilai positif.")
    return (f(x + h) - f(x - h)) / (2.0 * h)


def annuity_function(j: float, pv: float, payment: float, n_months: int) -> float:
    """Menghitung nilai fungsi anuitas f(j) = 1 - (1 + j)^(-n) - (PV / C) * j."""
    if pv <= 0.0 or payment <= 0.0 or n_months <= 0:
        raise ValueError("Pokok kredit, cicilan, dan tenor harus bernilai positif.")
    if j <= -1.0:
        raise ValueError("Suku bunga j harus lebih besar dari -1.")
    return 1.0 - (1.0 + j) ** (-n_months) - (pv / payment) * j


def annuity_derivative(j: float, pv: float, payment: float, n_months: int) -> float:
    """Menghitung turunan pertama f'(j) = n * (1 + j)^(-n - 1) - (PV / C)."""
    if pv <= 0.0 or payment <= 0.0 or n_months <= 0:
        raise ValueError("Pokok kredit, cicilan, dan tenor harus bernilai positif.")
    if j <= -1.0:
        raise ValueError("Suku bunga j harus lebih besar dari -1.")
    return n_months * ((1.0 + j) ** (-n_months - 1)) - (pv / payment)


def annuity_initial_guess(pv: float, payment: float, n_months: int) -> float:
    """Menghitung tebakan awal suku bunga bulanan j_0 = (1 - (PV / (n * C))^2) / (PV / C)."""
    if pv <= 0.0 or payment <= 0.0 or n_months <= 0:
        raise ValueError("Pokok kredit, cicilan, dan tenor harus bernilai positif.")
    ratio = pv / payment
    return (1.0 - (ratio / n_months) ** 2) / ratio


def annuity_present_value(j: float, payment: float, n_months: int) -> float:
    """Menghitung Present Value anuitas akhir PV = C * (1 - (1 + j)^(-n)) / j."""
    if payment <= 0.0 or n_months <= 0:
        raise ValueError("Cicilan dan tenor harus bernilai positif.")
    if abs(j) < 1e-12:
        return payment * n_months
    return payment * (1.0 - (1.0 + j) ** (-n_months)) / j


def effective_annual_rate(j_monthly: float, periods_per_year: int = 12) -> float:
    """Mengonversi suku bunga per periode j menjadi suku bunga efektif tahunan i = (1 + j)^m - 1."""
    if periods_per_year <= 0:
        raise ValueError("Jumlah periode per tahun harus positif.")
    return (1.0 + j_monthly) ** periods_per_year - 1.0


def newton_raphson_root(
    f: Callable[[float], float],
    df: Optional[Callable[[float], float]],
    x0: float,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> Tuple[float, List[Dict[str, float]]]:
    """Mencari akar persamaan f(x) = 0 dengan metode Newton-Raphson.

    RUMUS MATEMATIS:
        x_{k+1} = x_k - f(x_k) / f'(x_k)
    """
    if tol <= 0.0 or max_iter <= 0:
        raise ValueError("Toleransi dan maksimum iterasi harus bernilai positif.")

    x = float(x0)
    history: List[Dict[str, float]] = []

    for k in range(max_iter):
        fx = float(f(x))
        dfx = float(df(x)) if df is not None else numerical_derivative(f, x)
        if abs(dfx) < 1e-14:
            raise ZeroDivisionError("Turunan f'(x) mendekati nol sehingga iterasi dihentikan.")

        x_next = x - fx / dfx
        step_diff = abs(x_next - x)
        history.append(
            {
                "iterasi": k,
                "x_k": x,
                "fx": fx,
                "dfx": dfx,
                "x_next": x_next,
                "perubahan": step_diff,
            }
        )
        x = x_next
        if step_diff < tol:
            return x, history

    raise RuntimeError(f"Metode Newton-Raphson belum konvergen setelah {max_iter} iterasi.")


def solve_credit_interest(
    pv: float,
    payment: float,
    n_months: int,
    j0: Optional[float] = None,
    tol: float = 1e-5,
    max_iter: int = 100,
) -> Dict[str, object]:
    """Menghitung suku bunga bulanan dan efektif tahunan untuk suatu skema kredit."""
    guess = float(j0) if j0 is not None else annuity_initial_guess(pv, payment, n_months)
    root_j, history = newton_raphson_root(
        lambda j: annuity_function(j, pv, payment, n_months),
        lambda j: annuity_derivative(j, pv, payment, n_months),
        guess,
        tol=tol,
        max_iter=max_iter,
    )
    annual_i = effective_annual_rate(root_j, periods_per_year=12)
    pv_check = annuity_present_value(root_j, payment, n_months)
    return {
        "tenor_bulan": n_months,
        "cicilan_bulanan": payment,
        "pokok_kredit": pv,
        "tebakan_awal": guess,
        "bunga_bulanan": root_j,
        "bunga_efektif_tahunan": annual_i,
        "pv_model": pv_check,
        "selisih_pv": abs(pv_check - pv),
        "jumlah_iterasi": len(history),
        "riwayat": history,
    }


def bisection_method(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> Tuple[float, List[Dict[str, float]]]:
    """Mencari akar pada selang [a, b] menggunakan metode bagi dua sebagai pembanding."""
    if tol <= 0.0 or max_iter <= 0:
        raise ValueError("Toleransi dan maksimum iterasi harus bernilai positif.")
    fa, fb = float(f(a)), float(f(b))
    if fa * fb > 0.0:
        raise ValueError("Nilai f(a) dan f(b) harus berlawanan tanda.")

    left, right = float(a), float(b)
    history: List[Dict[str, float]] = []
    prev_mid = left

    for k in range(max_iter):
        mid = 0.5 * (left + right)
        fmid = float(f(mid))
        diff = abs(mid - prev_mid) if k > 0 else 0.5 * abs(right - left)
        history.append({"iterasi": k, "x_k": mid, "fx": fmid, "perubahan": diff})
        if abs(fmid) < tol or (k > 0 and diff < tol):
            return mid, history
        if fa * fmid < 0.0:
            right, fb = mid, fmid
        else:
            left, fa = mid, fmid
        prev_mid = mid

    return 0.5 * (left + right), history


def secant_method(
    f: Callable[[float], float],
    x0: float,
    x1: float,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> Tuple[float, List[Dict[str, float]]]:
    """Mencari akar menggunakan metode Secant tanpa turunan analitik sebagai pembanding."""
    if tol <= 0.0 or max_iter <= 0:
        raise ValueError("Toleransi dan maksimum iterasi harus bernilai positif.")

    x_prev, x_curr = float(x0), float(x1)
    f_prev, f_curr = float(f(x_prev)), float(f(x_curr))
    history: List[Dict[str, float]] = []

    for k in range(max_iter):
        denom = f_curr - f_prev
        if abs(denom) < 1e-14:
            raise ZeroDivisionError("Penyebut metode Secant mendekati nol.")
        x_next = x_curr - f_curr * (x_curr - x_prev) / denom
        diff = abs(x_next - x_curr)
        history.append({"iterasi": k, "x_k": x_curr, "fx": f_curr, "perubahan": diff})
        if diff < tol:
            return x_next, history
        x_prev, f_prev = x_curr, f_curr
        x_curr, f_curr = x_next, float(f(x_next))

    raise RuntimeError(f"Metode Secant belum konvergen setelah {max_iter} iterasi.")


def estimate_convergence_order(errors: List[float]) -> float:
    """Mengestimasi orde konvergensi empiris p dari barisan galat |x_k - x*|."""
    valid = [(abs(errors[k]), abs(errors[k + 1])) for k in range(len(errors) - 1)]
    pairs = [(math.log(e0), math.log(e1)) for e0, e1 in valid if e0 > 1e-13 and e1 > 1e-13]
    if len(pairs) < 2:
        return float("nan")
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-15 else float("nan")
