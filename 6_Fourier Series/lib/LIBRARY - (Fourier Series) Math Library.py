"""
Library Matematis Mandiri: Deret Fourier (Fourier Series).

Modul ini menyediakan implementasi mandiri dari nol (tanpa SciPy atau NumPy FFT)
untuk integrasi numerik komposit, perhitungan koefisien Deret Fourier bentuk
trigonometri, amplitudo-fase, dan eksponensial kompleks, redaman fenomena Gibbs
dengan faktor sigma Lanczos, gelombang periodik kanonik beserta koefisien
analitis eksaknya, serta verifikasi Teorema Parseval dan ortogonalitas basis.

RUMUS MATEMATIS:
1. Frekuensi sudut fundamental:
       omega_0 = 2 * pi / T
2. Deret Fourier trigonometri berhingga (orde N):
       f(t) ~= a_0 / 2 + sum_{k=1}^{N} [a_k * cos(k * omega_0 * t)
                                        + b_k * sin(k * omega_0 * t)]
3. Koefisien Fourier via integrasi numerik mandiri:
       a_0 = (2 / T) * integral_0^T f(t) dt
       a_k = (2 / T) * integral_0^T f(t) * cos(k * omega_0 * t) dt
       b_k = (2 / T) * integral_0^T f(t) * sin(k * omega_0 * t) dt
4. Bentuk amplitudo-fase:
       c_k   = sqrt(a_k^2 + b_k^2)
       phi_k = atan2(-b_k, a_k)
       a_k*cos(k*omega_0*t) + b_k*sin(k*omega_0*t) = c_k * cos(k*omega_0*t + phi_k)
5. Bentuk eksponensial kompleks:
       C_k = (1 / T) * integral_0^T f(t) * exp(-i * k * omega_0 * t) dt
       f(t) ~= sum_{k=-N}^{N} C_k * exp(i * k * omega_0 * t)
6. Faktor sigma Lanczos (peredam fenomena Gibbs):
       sigma_k = sin(pi * k / (N + 1)) / (pi * k / (N + 1))
7. Identitas Parseval (konservasi daya rata-rata):
       (1 / T) * integral_0^T |f(t)|^2 dt = (a_0 / 2)^2 + (1 / 2) * sum_{k=1}^{inf} (a_k^2 + b_k^2)
8. Metrik galat L^2 pada satu periode [0, T]:
       ISE  = integral_0^T [f(t) - S_N(t)]^2 dt
       MSE  = ISE / T
       RMSE = sqrt(MSE)
       SNR  = 10 * log10(integral_0^T |f(t)|^2 dt / ISE)  [dB]
"""

from __future__ import annotations

import cmath
import math
from typing import Callable, Dict, Iterable, List, Sequence, Tuple, Union

NumericScalar = Union[int, float]
RealFunc = Callable[[float], float]
ComplexFunc = Callable[[float], complex]


# ==============================================================================
# VALIDASI PARAMETER
# ==============================================================================
def _validate_positive(value: float, name: str) -> float:
    """Memastikan parameter bernilai bilangan real positif berhingga."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Parameter '{name}' harus bernilai positif berhingga, diperoleh {value}.")
    return val


def _validate_non_negative_int(value: int, name: str) -> int:
    """Memastikan parameter berupa bilangan bulat non-negatif."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Parameter '{name}' harus bilangan bulat >= 0, diperoleh {value}.")
    return value


def _validate_subintervals(n_subintervals: int, require_even: bool = False) -> int:
    """Memastikan jumlah subinterval integrasi valid."""
    if isinstance(n_subintervals, bool) or not isinstance(n_subintervals, int) or n_subintervals < 2:
        raise ValueError(f"n_subintervals harus bilangan bulat >= 2, diperoleh {n_subintervals}.")
    if require_even and n_subintervals % 2 != 0:
        raise ValueError(
            f"Aturan Simpson 1/3 membutuhkan n_subintervals genap, diperoleh {n_subintervals}."
        )
    return n_subintervals


# ==============================================================================
# INTEGRATOR NUMERIK MANDIRI (DARI NOL)
# ==============================================================================
def integrate_trapezoid(
    func: RealFunc,
    a: float,
    b: float,
    n_subintervals: int = 2000,
    endpoint_eps: float = 0.0,
) -> float:
    """
    Menghitung integral tentu real dengan Aturan Trapesium Komposit.

    RUMUS MATEMATIS:
        h = (b - a) / M
        integral_a^b g(t) dt ~= h * [0.5 * (g(t_0) + g(t_M)) + sum_{j=1}^{M-1} g(t_j)]

    Parameter `endpoint_eps` (fraksi kecil dari h) berguna bila fungsi periodik
    memiliki loncatan batas di t = a atau t = b agar dievaluasi pada limit sepihak
    a^+ dan b^-.
    """
    a_val = float(a)
    b_val = float(b)
    m = _validate_subintervals(n_subintervals, require_even=False)
    if b_val == a_val:
        return 0.0

    h = (b_val - a_val) / m
    eps = endpoint_eps * abs(h)
    t_start = a_val + eps if b_val > a_val else a_val - eps
    t_end = b_val - eps if b_val > a_val else b_val + eps

    # Evaluasi ujung interval dengan bobot 1/2
    total = 0.5 * (func(t_start) + func(t_end))
    # Penjumlahan seluruh titik interior t_j = a + j*h
    for j in range(1, m):
        total += func(a_val + j * h)
    return total * h


def integrate_simpson(
    func: RealFunc,
    a: float,
    b: float,
    n_subintervals: int = 2000,
    endpoint_eps: float = 0.0,
) -> float:
    """
    Menghitung integral tentu real dengan Aturan Simpson 1/3 Komposit (orde galat O(h^4)).

    RUMUS MATEMATIS:
        h = (b - a) / M  (M genap)
        integral_a^b g(t) dt ~= (h / 3) * [g(t_0) + g(t_M)
                                           + 4 * sum_{j ganjil} g(t_j)
                                           + 2 * sum_{j genap}  g(t_j)]
    """
    a_val = float(a)
    b_val = float(b)
    m = _validate_subintervals(n_subintervals, require_even=True)
    if b_val == a_val:
        return 0.0

    h = (b_val - a_val) / m
    eps = endpoint_eps * abs(h)
    t_start = a_val + eps if b_val > a_val else a_val - eps
    t_end = b_val - eps if b_val > a_val else b_val + eps

    # Kontribusi titik ujung dengan bobot 1
    total = func(t_start) + func(t_end)
    sum_odd = 0.0
    sum_even = 0.0

    # Akumulasi titik ganjil (bobot 4) dan genap interior (bobot 2)
    for j in range(1, m):
        val = func(a_val + j * h)
        if j % 2 == 1:
            sum_odd += val
        else:
            sum_even += val

    return (h / 3.0) * (total + 4.0 * sum_odd + 2.0 * sum_even)


def integrate_complex_simpson(
    func: ComplexFunc,
    a: float,
    b: float,
    n_subintervals: int = 2000,
    endpoint_eps: float = 0.0,
) -> complex:
    """
    Menghitung integral tentu fungsi bernilai kompleks dengan Simpson 1/3 Komposit.

    RUMUS MATEMATIS:
        integral_a^b [u(t) + i*v(t)] dt = integral_a^b u(t) dt + i * integral_a^b v(t) dt
    """
    a_val = float(a)
    b_val = float(b)
    m = _validate_subintervals(n_subintervals, require_even=True)
    if b_val == a_val:
        return 0j

    h = (b_val - a_val) / m
    eps = endpoint_eps * abs(h)
    t_start = a_val + eps if b_val > a_val else a_val - eps
    t_end = b_val - eps if b_val > a_val else b_val + eps

    end_sum = func(t_start) + func(t_end)
    odd_sum = 0j
    even_sum = 0j
    for j in range(1, m):
        val = func(a_val + j * h)
        if j % 2 == 1:
            odd_sum += val
        else:
            even_sum += val

    return (h / 3.0) * (end_sum + 4.0 * odd_sum + 2.0 * even_sum)


# ==============================================================================
# GELOMBANG PERIODIK KANONIK & KOEFISIEN ANALITIS EKSAK
# ==============================================================================
def sawtooth_wave(t: float, amplitude: float = 1.0, period: float = 1.0, offset: float = 0.0) -> float:
    """
    Mengevaluasi gelombang gigi gergaji (sawtooth wave) periodik berperiode T.

    RUMUS MATEMATIS:
        Untuk u = t mod T pada [0, T):
            p(t) = A_0 + (2 * A / T) * (T / 2 - u)
        Bernilai A_0 + A saat u -> 0^+ dan A_0 - A saat u -> T^-.
    """
    T = _validate_positive(period, "period")
    u = float(t) % T
    return float(offset) + (2.0 * float(amplitude) / T) * (0.5 * T - u)


def sawtooth_exact_coefficients(
    n_harmonics: int,
    amplitude: float = 1.0,
    offset: float = 0.0,
) -> Dict[str, object]:
    """
    Mengembalikan koefisien Deret Fourier analitis eksak gelombang gigi gergaji.

    RUMUS MATEMATIS:
        a_0 = 2 * A_0
        a_k = 0
        b_k = (2 * A) / (k * pi),   k = 1, 2, ..., N
    """
    n = _validate_non_negative_int(n_harmonics, "n_harmonics")
    A = float(amplitude)
    a0 = 2.0 * float(offset)
    ak = [0.0 for _ in range(1, n + 1)]
    bk = [(2.0 * A) / (k * math.pi) for k in range(1, n + 1)]
    return {"a0": a0, "ak": ak, "bk": bk, "harmonics": list(range(1, n + 1))}


def square_wave(t: float, amplitude: float = 1.0, period: float = 1.0, offset: float = 0.0) -> float:
    """
    Mengevaluasi gelombang kotak (square wave) ganjil periodik berperiode T.

    RUMUS MATEMATIS:
        Untuk u = t mod T pada [0, T):
            f(t) = A_0 + A,   jika 0 < u < T / 2
            f(t) = A_0 - A,   jika T / 2 < u < T
            f(t) = A_0,       pada titik lompatan u = 0 atau u = T / 2 (nilai tengah Dirichlet)
    """
    T = _validate_positive(period, "period")
    u = float(t) % T
    half_T = 0.5 * T
    tol = 1e-12 * T
    if u < tol or abs(u - half_T) < tol or abs(u - T) < tol:
        return float(offset)
    return float(offset) + (float(amplitude) if u < half_T else -float(amplitude))


def square_exact_coefficients(
    n_harmonics: int,
    amplitude: float = 1.0,
    offset: float = 0.0,
) -> Dict[str, object]:
    """
    Mengembalikan koefisien Deret Fourier analitis eksak gelombang kotak ganjil.

    RUMUS MATEMATIS:
        a_0 = 2 * A_0
        a_k = 0
        b_k = (4 * A) / (k * pi) untuk k ganjil, dan b_k = 0 untuk k genap.
    """
    n = _validate_non_negative_int(n_harmonics, "n_harmonics")
    A = float(amplitude)
    a0 = 2.0 * float(offset)
    ak = [0.0 for _ in range(1, n + 1)]
    bk = [((4.0 * A) / (k * math.pi)) if (k % 2 == 1) else 0.0 for k in range(1, n + 1)]
    return {"a0": a0, "ak": ak, "bk": bk, "harmonics": list(range(1, n + 1))}


def triangle_wave(t: float, amplitude: float = 1.0, period: float = 1.0, offset: float = 0.0) -> float:
    """
    Mengevaluasi gelombang segitiga (triangle wave) genap kontinu berperiode T.

    RUMUS MATEMATIS:
        Untuk u = (t mod T) / T pada [0, 1):
            f(t) = A_0 + A * (4 * |u - 0.5| - 1)
        Bernilai A_0 + A di u = 0 dan A_0 - A di u = 0.5.
    """
    T = _validate_positive(period, "period")
    u = (float(t) % T) / T
    return float(offset) + float(amplitude) * (4.0 * abs(u - 0.5) - 1.0)


def triangle_exact_coefficients(
    n_harmonics: int,
    amplitude: float = 1.0,
    offset: float = 0.0,
) -> Dict[str, object]:
    """
    Mengembalikan koefisien Deret Fourier analitis eksak gelombang segitiga genap.

    RUMUS MATEMATIS:
        a_0 = 2 * A_0
        a_k = (8 * A) / (pi^2 * k^2) untuk k ganjil, dan a_k = 0 untuk k genap.
        b_k = 0
    """
    n = _validate_non_negative_int(n_harmonics, "n_harmonics")
    A = float(amplitude)
    a0 = 2.0 * float(offset)
    ak = [
        ((8.0 * A) / ((math.pi ** 2) * (k ** 2))) if (k % 2 == 1) else 0.0
        for k in range(1, n + 1)
    ]
    bk = [0.0 for _ in range(1, n + 1)]
    return {"a0": a0, "ak": ak, "bk": bk, "harmonics": list(range(1, n + 1))}


# ==============================================================================
# KOEFISIEN & EVALUASI DERET FOURIER
# ==============================================================================
def compute_fourier_coefficients(
    func: RealFunc,
    period: float,
    n_harmonics: int,
    n_subintervals: int = 2000,
    method: str = "simpson",
) -> Dict[str, object]:
    """
    Menghitung koefisien Deret Fourier trigonometri (a_0, a_k, b_k) secara numerik.

    RUMUS MATEMATIS:
        omega_0 = 2 * pi / T
        a_0 = (2 / T) * integral_0^T f(t) dt
        a_k = (2 / T) * integral_0^T f(t) * cos(k * omega_0 * t) dt
        b_k = (2 / T) * integral_0^T f(t) * sin(k * omega_0 * t) dt
    """
    T = _validate_positive(period, "period")
    n = _validate_non_negative_int(n_harmonics, "n_harmonics")
    method_clean = method.strip().lower()
    if method_clean not in ("simpson", "trapezoid"):
        raise ValueError(f"Metode integrasi tidak dikenal: '{method}'. Gunakan 'simpson' atau 'trapezoid'.")

    integrator = integrate_simpson if method_clean == "simpson" else integrate_trapezoid
    _validate_subintervals(n_subintervals, require_even=(method_clean == "simpson"))

    omega0 = (2.0 * math.pi) / T
    # Pergeseran epsilon ujung interval agar diskontinuitas di t=0 atau t=T mengambil limit sepihak (0^+, T^-)
    eps = 1e-9

    # a_0 = (2 / T) * integral_0^T f(t) dt
    a0 = (2.0 / T) * integrator(func, 0.0, T, n_subintervals=n_subintervals, endpoint_eps=eps)

    ak: List[float] = []
    bk: List[float] = []
    for k in range(1, n + 1):
        omega_k = k * omega0
        # a_k = (2 / T) * integral_0^T f(t) * cos(k * omega_0 * t) dt
        val_a = (2.0 / T) * integrator(
            lambda t, wk=omega_k: func(t) * math.cos(wk * t),
            0.0,
            T,
            n_subintervals=n_subintervals,
            endpoint_eps=eps,
        )
        # b_k = (2 / T) * integral_0^T f(t) * sin(k * omega_0 * t) dt
        val_b = (2.0 / T) * integrator(
            lambda t, wk=omega_k: func(t) * math.sin(wk * t),
            0.0,
            T,
            n_subintervals=n_subintervals,
            endpoint_eps=eps,
        )
        ak.append(val_a)
        bk.append(val_b)

    return {
        "period": T,
        "omega0": omega0,
        "a0": a0,
        "ak": ak,
        "bk": bk,
        "harmonics": list(range(1, n + 1)),
        "method": method_clean,
    }


def compute_amplitude_phase(
    ak: Sequence[float],
    bk: Sequence[float],
) -> Tuple[List[float], List[float]]:
    """
    Mengonversi koefisien (a_k, b_k) ke bentuk amplitudo-fase (c_k, phi_k).

    RUMUS MATEMATIS:
        c_k   = sqrt(a_k^2 + b_k^2)
        phi_k = atan2(-b_k, a_k)
        sehingga: a_k * cos(k*omega_0*t) + b_k * sin(k*omega_0*t) = c_k * cos(k*omega_0*t + phi_k)
    """
    if len(ak) != len(bk):
        raise ValueError("Panjang vektor ak dan bk harus sama.")
    amplitudes: List[float] = []
    phases: List[float] = []
    for a_val, b_val in zip(ak, bk):
        c_k = math.hypot(a_val, b_val)
        phi_k = math.atan2(-b_val, a_val) if c_k > 1e-15 else 0.0
        amplitudes.append(c_k)
        phases.append(phi_k)
    return amplitudes, phases


def compute_complex_coefficients(
    func: RealFunc,
    period: float,
    n_harmonics: int,
    n_subintervals: int = 2000,
) -> Dict[int, complex]:
    """
    Menghitung koefisien Deret Fourier eksponensial kompleks C_k untuk k = -N..N.

    RUMUS MATEMATIS:
        C_k = (1 / T) * integral_0^T f(t) * exp(-i * k * omega_0 * t) dt
        Hubungan dengan bentuk trigonometri:
            C_0  = a_0 / 2
            C_k  = (a_k - i * b_k) / 2   (k > 0)
            C_-k = (a_k + i * b_k) / 2   (k > 0)
    """
    T = _validate_positive(period, "period")
    n = _validate_non_negative_int(n_harmonics, "n_harmonics")
    _validate_subintervals(n_subintervals, require_even=True)

    omega0 = (2.0 * math.pi) / T
    eps = 1e-9
    coeffs: Dict[int, complex] = {}

    for k in range(-n, n + 1):
        omega_k = k * omega0
        # C_k = (1 / T) * integral_0^T f(t) * e^{-i * k * omega_0 * t} dt
        c_val = (1.0 / T) * integrate_complex_simpson(
            lambda t, wk=omega_k: func(t) * cmath.exp(complex(0.0, -wk * t)),
            0.0,
            T,
            n_subintervals=n_subintervals,
            endpoint_eps=eps,
        )
        coeffs[k] = c_val
    return coeffs


def lanczos_sigma_factor(k: int, n_harmonics: int) -> float:
    """
    Menghitung faktor sigma Lanczos untuk meredam osilasi fenomena Gibbs.

    RUMUS MATEMATIS:
        sigma_k = sin(pi * k / (N + 1)) / (pi * k / (N + 1))   untuk k >= 1
        sigma_0 = 1
    """
    _validate_non_negative_int(k, "k")
    n = _validate_non_negative_int(n_harmonics, "n_harmonics")
    if k == 0:
        return 1.0
    arg = (math.pi * k) / (n + 1)
    return math.sin(arg) / arg


def evaluate_fourier_series(
    t_values: Union[NumericScalar, Iterable[NumericScalar]],
    a0: float,
    ak: Sequence[float],
    bk: Sequence[float],
    period: float,
    use_lanczos: bool = False,
) -> Union[float, List[float]]:
    """
    Mengevaluasi jumlah parsial Deret Fourier trigonometri S_N(t).

    RUMUS MATEMATIS:
        S_N(t) = a_0 / 2 + sum_{k=1}^{N} sigma_k * [a_k * cos(k * omega_0 * t)
                                                    + b_k * sin(k * omega_0 * t)]
        dengan sigma_k = 1 jika use_lanczos=False, atau faktor Lanczos jika True.
    """
    T = _validate_positive(period, "period")
    if len(ak) != len(bk):
        raise ValueError("Panjang vektor ak dan bk harus sama.")

    n = len(ak)
    omega0 = (2.0 * math.pi) / T
    weights = [lanczos_sigma_factor(k, n) if use_lanczos else 1.0 for k in range(1, n + 1)]

    def _eval_single(t: float) -> float:
        total = 0.5 * a0
        for idx in range(n):
            k = idx + 1
            theta = k * omega0 * t
            total += weights[idx] * (ak[idx] * math.cos(theta) + bk[idx] * math.sin(theta))
        return total

    if isinstance(t_values, (int, float)):
        return _eval_single(float(t_values))
    return [_eval_single(float(t)) for t in t_values]


def evaluate_complex_fourier_series(
    t_values: Union[NumericScalar, Iterable[NumericScalar]],
    complex_coeffs: Dict[int, complex],
    period: float,
) -> Union[complex, List[complex]]:
    """
    Mengevaluasi jumlah parsial Deret Fourier bentuk eksponensial kompleks.

    RUMUS MATEMATIS:
        S_N(t) = sum_{k=-N}^{N} C_k * exp(i * k * omega_0 * t)
    """
    T = _validate_positive(period, "period")
    omega0 = (2.0 * math.pi) / T

    def _eval_single(t: float) -> complex:
        total = 0j
        for k, ck in complex_coeffs.items():
            total += ck * cmath.exp(complex(0.0, k * omega0 * t))
        return total

    if isinstance(t_values, (int, float)):
        return _eval_single(float(t_values))
    return [_eval_single(float(t)) for t in t_values]


# ==============================================================================
# PARSEVAL, METRIK GALAT L^2, DAN ORTOGONALITAS BASIS
# ==============================================================================
def verify_parseval(
    func: RealFunc,
    period: float,
    a0: float,
    ak: Sequence[float],
    bk: Sequence[float],
    n_subintervals: int = 2000,
) -> Dict[str, float]:
    """
    Memverifikasi Teorema Parseval antara daya domain waktu dan spektrum harmonik.

    RUMUS MATEMATIS:
        P_waktu      = (1 / T) * integral_0^T |f(t)|^2 dt
        P_frekuensi  = (a_0 / 2)^2 + (1 / 2) * sum_{k=1}^{N} (a_k^2 + b_k^2)
        Rasio Energi = P_frekuensi / P_waktu
    """
    T = _validate_positive(period, "period")
    if len(ak) != len(bk):
        raise ValueError("Panjang vektor ak dan bk harus sama.")

    # Daya rata-rata domain waktu via Simpson 1/3
    time_power = (1.0 / T) * integrate_simpson(
        lambda t: func(t) ** 2,
        0.0,
        T,
        n_subintervals=n_subintervals,
        endpoint_eps=1e-9,
    )
    # Daya kumulatif domain frekuensi hingga harmonik N
    freq_power = (0.5 * a0) ** 2 + 0.5 * sum(a * a + b * b for a, b in zip(ak, bk))
    abs_diff = abs(time_power - freq_power)
    energy_ratio = (freq_power / time_power) if time_power > 0.0 else 1.0

    return {
        "time_power": time_power,
        "freq_power": freq_power,
        "abs_diff": abs_diff,
        "energy_ratio": energy_ratio,
    }


def compute_error_metrics(
    func: RealFunc,
    period: float,
    a0: float,
    ak: Sequence[float],
    bk: Sequence[float],
    n_subintervals: int = 2000,
    use_lanczos: bool = False,
) -> Dict[str, float]:
    """
    Menghitung metrik galat aproksimasi L^2 (ISE, MSE, RMSE, dan SNR dB) pada [0, T].

    RUMUS MATEMATIS:
        e(t) = f(t) - S_N(t)
        ISE  = integral_0^T [e(t)]^2 dt
        MSE  = ISE / T
        RMSE = sqrt(MSE)
        SNR  = 10 * log10(integral_0^T [f(t)]^2 dt / ISE)
    """
    T = _validate_positive(period, "period")
    n = len(ak)
    if n != len(bk):
        raise ValueError("Panjang vektor ak dan bk harus sama.")

    omega0 = (2.0 * math.pi) / T
    weights = [lanczos_sigma_factor(k, n) if use_lanczos else 1.0 for k in range(1, n + 1)]

    def _squared_error(t: float) -> float:
        approx = 0.5 * a0
        for idx in range(n):
            theta = (idx + 1) * omega0 * t
            approx += weights[idx] * (ak[idx] * math.cos(theta) + bk[idx] * math.sin(theta))
        diff = func(t) - approx
        return diff * diff

    # ISE = integral_0^T [f(t) - S_N(t)]^2 dt
    ise = integrate_simpson(_squared_error, 0.0, T, n_subintervals=n_subintervals, endpoint_eps=1e-9)
    signal_energy = integrate_simpson(
        lambda t: func(t) ** 2, 0.0, T, n_subintervals=n_subintervals, endpoint_eps=1e-9
    )
    mse = ise / T
    rmse = math.sqrt(max(mse, 0.0))
    snr_db = 10.0 * math.log10(signal_energy / ise) if ise > 1e-18 and signal_energy > 0.0 else float("inf")

    return {
        "ise": ise,
        "mse": mse,
        "rmse": rmse,
        "snr_db": snr_db,
        "signal_energy": signal_energy,
    }


def check_orthogonality_matrix(
    period: float,
    max_order: int = 3,
    n_subintervals: int = 1000,
) -> Tuple[List[str], List[List[float]]]:
    """
    Menghitung matriks hasil kali dalam basis ortonormal Fourier pada [0, T].

    RUMUS MATEMATIS:
        Basis: phi_0(t) = 1 / sqrt(2),
               phi_{2k-1}(t) = cos(k * omega_0 * t),
               phi_{2k}(t)   = sin(k * omega_0 * t),  k = 1..M
        Hasil kali dalam:
            <phi_i, phi_j> = (2 / T) * integral_0^T phi_i(t) * phi_j(t) dt = delta_{ij}
    """
    T = _validate_positive(period, "period")
    m = _validate_non_negative_int(max_order, "max_order")
    omega0 = (2.0 * math.pi) / T

    labels: List[str] = ["1/sqrt(2)"]
    basis: List[RealFunc] = [lambda _t: 1.0 / math.sqrt(2.0)]
    for k in range(1, m + 1):
        wk = k * omega0
        labels.append(f"cos({k}w0t)")
        basis.append(lambda t, w=wk: math.cos(w * t))
        labels.append(f"sin({k}w0t)")
        basis.append(lambda t, w=wk: math.sin(w * t))

    size = len(basis)
    matrix: List[List[float]] = []
    for i in range(size):
        row: List[float] = []
        for j in range(size):
            inner = (2.0 / T) * integrate_simpson(
                lambda t, fi=basis[i], fj=basis[j]: fi(t) * fj(t),
                0.0,
                T,
                n_subintervals=n_subintervals,
            )
            row.append(inner)
        matrix.append(row)
    return labels, matrix


if __name__ == "__main__":
    # Demonstrasi ringkas verifikasi mandiri library Deret Fourier
    T_demo = 0.0002
    res = compute_fourier_coefficients(
        lambda t: sawtooth_wave(t, amplitude=1.0, period=T_demo),
        period=T_demo,
        n_harmonics=4,
    )
    exact = sawtooth_exact_coefficients(4, amplitude=1.0)
    max_err = max(abs(n_val - e_val) for n_val, e_val in zip(res["bk"], exact["bk"]))
    print(f"[INFO] Fourier Series Math Library siap | Max |b_k num - exact| (N=4) = {max_err:.3e}")
