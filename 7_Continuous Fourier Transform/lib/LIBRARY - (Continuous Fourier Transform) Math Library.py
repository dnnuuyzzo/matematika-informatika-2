"""
Library Matematis Mandiri: Transformasi Fourier Kontinu (Continuous Fourier Transform / CFT).

Modul ini menyediakan implementasi mandiri dari nol (tanpa SciPy atau NumPy FFT)
untuk perhitungan Transformasi Fourier Kontinu maju (Forward CFT) dan invers
(Inverse CFT) berbasis kuadratur numerik Trapesium dan Simpson 1/3 komposit,
empat pasangan analitis CFT eksak, konvolusi kontinu numerik, verifikasi Teorema
Plancherel/Parseval, perhitungan produk ketidakpastian waktu-frekuensi, serta
spektrum magnitudo dan fase.

RUMUS MATEMATIS:
1. Forward CFT (konvensi frekuensi biasa xi dalam Hz):
       F(xi) = integral_{-inf}^{+inf} f(t) * exp(-i * 2 * pi * xi * t) dt
2. Inverse CFT:
       f(t)  = integral_{-inf}^{+inf} F(xi) * exp(+i * 2 * pi * xi * t) dxi
3. Pasangan CFT analitis eksak:
   a) Pulsa Gaussian (alpha > 0):
          exp(-alpha * t^2)  <->  sqrt(pi / alpha) * exp(-(pi^2 * xi^2) / alpha)
   b) Pulsa Persegi / Rect-Sinc (T > 0):
          rect(t / T)        <->  T * sinc(T * xi) = T * sin(pi * T * xi) / (pi * T * xi)
   c) Peluruhan Eksponensial Satu Sisi (a > 0, respons impuls filter RC):
          exp(-a * t) * u(t) <->  1 / (a + i * 2 * pi * xi)
   d) Eksponensial Dua Sisi (a > 0):
          exp(-a * |t|)      <->  (2 * a) / (a^2 + (2 * pi * xi)^2)
4. Konvolusi kontinu:
       (f * g)(t) = integral_{-inf}^{+inf} f(tau) * g(t - tau) dtau
5. Teorema Plancherel / Parseval (konservasi energi):
       integral_{-inf}^{+inf} |f(t)|^2 dt = integral_{-inf}^{+inf} |F(xi)|^2 dxi
6. Prinsip ketidakpastian waktu-frekuensi (batas bawah Heisenberg-Gabor):
       Delta_t * Delta_xi >= 1 / (4 * pi)
"""

from __future__ import annotations

import cmath
import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

ComplexLike = Union[int, float, complex]
SignalFunc = Callable[[float], ComplexLike]


# ==============================================================================
# VALIDASI & PEMBENTUKAN GRID SERAGAM
# ==============================================================================
def _validate_positive(value: float, name: str) -> float:
    """Memastikan parameter bernilai bilangan real positif berhingga."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Parameter '{name}' harus bernilai positif berhingga, diperoleh {value}.")
    return val


def _validate_method(method: str) -> str:
    """Memvalidasi pilihan metode kuadratur numerik."""
    clean = method.strip().lower()
    if clean not in ("simpson", "trapezoid"):
        raise ValueError(f"Metode integrasi tidak dikenal: '{method}'. Gunakan 'simpson' atau 'trapezoid'.")
    return clean


def uniform_grid(x_min: float, x_max: float, n_subintervals: int) -> Tuple[List[float], float]:
    """
    Membangun grid seragam sebanyak (n_subintervals + 1) titik pada [x_min, x_max].

    RUMUS MATEMATIS:
        dx  = (x_max - x_min) / M
        x_j = x_min + j * dx,   j = 0, 1, ..., M
    """
    a = float(x_min)
    b = float(x_max)
    if not (math.isfinite(a) and math.isfinite(b)) or b <= a:
        raise ValueError(f"Batas interval tidak valid: [{x_min}, {x_max}].")
    if isinstance(n_subintervals, bool) or not isinstance(n_subintervals, int) or n_subintervals < 2:
        raise ValueError(f"n_subintervals harus bilangan bulat >= 2, diperoleh {n_subintervals}.")

    dx = (b - a) / n_subintervals
    grid = [a + j * dx for j in range(n_subintervals + 1)]
    return grid, dx


# ==============================================================================
# INTEGRATOR NUMERIK KOMPLEKS MANDIRI (DARI NOL)
# ==============================================================================
def integrate_trapezoid_complex(values: Sequence[ComplexLike], dx: float) -> complex:
    """
    Menghitung integral tentu kompleks dari sampel seragam dengan Aturan Trapesium Komposit.

    RUMUS MATEMATIS:
        integral ~= dx * [0.5 * (y_0 + y_M) + sum_{j=1}^{M-1} y_j]
    """
    n_pts = len(values)
    if n_pts < 2:
        raise ValueError("Minimal 2 titik sampel diperlukan untuk integrasi Trapesium.")
    step = _validate_positive(dx, "dx")

    total = 0.5 * (complex(values[0]) + complex(values[-1]))
    for j in range(1, n_pts - 1):
        total += complex(values[j])
    return total * step


def integrate_simpson_complex(values: Sequence[ComplexLike], dx: float) -> complex:
    """
    Menghitung integral tentu kompleks dari sampel seragam dengan Aturan Simpson 1/3 Komposit.

    RUMUS MATEMATIS:
        M = len(values) - 1  (M harus genap)
        integral ~= (dx / 3) * [y_0 + y_M + 4 * sum_{j ganjil} y_j + 2 * sum_{j genap} y_j]
    """
    n_pts = len(values)
    m = n_pts - 1
    if m < 2 or m % 2 != 0:
        raise ValueError(
            f"Simpson 1/3 membutuhkan jumlah subinterval genap >= 2 (jumlah titik ganjil >= 3), diperoleh {n_pts} titik."
        )
    step = _validate_positive(dx, "dx")

    end_sum = complex(values[0]) + complex(values[-1])
    odd_sum = 0j
    even_sum = 0j
    for j in range(1, m):
        v = complex(values[j])
        if j % 2 == 1:
            odd_sum += v
        else:
            even_sum += v
    return (step / 3.0) * (end_sum + 4.0 * odd_sum + 2.0 * even_sum)


def _integrate_samples(values: Sequence[ComplexLike], dx: float, method: str) -> complex:
    """Memilih integrator numerik komposit sesuai metode yang diminta."""
    clean = _validate_method(method)
    if clean == "simpson":
        return integrate_simpson_complex(values, dx)
    return integrate_trapezoid_complex(values, dx)


def _resolve_grid_and_samples(
    source: Union[SignalFunc, Sequence[ComplexLike]],
    x_min: Optional[float],
    x_max: Optional[float],
    n_subintervals: int,
    grid: Optional[Sequence[float]],
    method: str,
) -> Tuple[List[float], List[complex], float]:
    """Menyiapkan grid seragam, sampel kompleks, dan jarak langkah dx dari callable atau array."""
    clean = _validate_method(method)
    if callable(source):
        if grid is not None:
            pts = [float(x) for x in grid]
            if len(pts) < 2:
                raise ValueError("Grid harus memuat minimal 2 titik.")
            dx = pts[1] - pts[0]
        else:
            if x_min is None or x_max is None:
                raise ValueError("Saat sumber berupa fungsi, sediakan (t_min/xi_min, t_max/xi_max) atau grid.")
            if clean == "simpson" and n_subintervals % 2 != 0:
                raise ValueError("Simpson 1/3 memerlukan n_subintervals genap.")
            pts, dx = uniform_grid(x_min, x_max, n_subintervals)
        samples = [complex(source(x)) for x in pts]
        return pts, samples, dx

    if grid is None:
        raise ValueError("Saat sumber berupa larik sampel, parameter grid wajib diberikan.")
    pts = [float(x) for x in grid]
    samples = [complex(v) for v in source]
    if len(pts) != len(samples) or len(pts) < 2:
        raise ValueError("Panjang grid dan sampel harus sama serta minimal 2 titik.")
    dx = pts[1] - pts[0]
    if dx <= 0.0:
        raise ValueError("Grid harus terurut naik dengan jarak langkah positif.")
    return pts, samples, dx


# ==============================================================================
# FORWARD CFT & INVERSE CFT NUMERIK MANDIRI
# ==============================================================================
def cft_numerical(
    source: Union[SignalFunc, Sequence[ComplexLike]],
    xi_values: Iterable[float],
    t_min: Optional[float] = None,
    t_max: Optional[float] = None,
    n_subintervals: int = 1000,
    t_grid: Optional[Sequence[float]] = None,
    method: str = "simpson",
) -> List[complex]:
    """
    Menghitung Transformasi Fourier Kontinu maju (Forward CFT) secara numerik.

    RUMUS MATEMATIS:
        F(xi) = integral_{t_min}^{t_max} f(t) * exp(-i * 2 * pi * xi * t) dt
              = integral_{t_min}^{t_max} f(t) * [cos(2*pi*xi*t) - i*sin(2*pi*xi*t)] dt
    """
    clean = _validate_method(method)
    pts, samples, dt = _resolve_grid_and_samples(source, t_min, t_max, n_subintervals, t_grid, clean)

    # Bobot kuadratur tetap per titik grid agar komputasi efisien O(M_xi * M_t)
    m = len(pts) - 1
    if clean == "simpson":
        if m % 2 != 0:
            raise ValueError("Simpson 1/3 memerlukan jumlah subinterval genap.")
        weights = [1.0] + [4.0 if j % 2 == 1 else 2.0 for j in range(1, m)] + [1.0]
        scale = dt / 3.0
    else:
        weights = [0.5] + [1.0] * (m - 1) + [0.5]
        scale = dt

    weighted_samples = [w * s for w, s in zip(weights, samples)]
    two_pi = 2.0 * math.pi
    spectrum: List[complex] = []

    for xi_raw in xi_values:
        xi = float(xi_raw)
        factor = -two_pi * xi
        acc = 0j
        # F(xi) ~= scale * sum_j w_j * f(t_j) * exp(-i * 2 * pi * xi * t_j)
        for t_val, ws in zip(pts, weighted_samples):
            theta = factor * t_val
            acc += ws * complex(math.cos(theta), math.sin(theta))
        spectrum.append(acc * scale)
    return spectrum


def icft_numerical(
    source: Union[SignalFunc, Sequence[ComplexLike]],
    t_values: Iterable[float],
    xi_min: Optional[float] = None,
    xi_max: Optional[float] = None,
    n_subintervals: int = 1000,
    xi_grid: Optional[Sequence[float]] = None,
    method: str = "simpson",
) -> List[complex]:
    """
    Menghitung Invers Transformasi Fourier Kontinu (Inverse CFT) secara numerik.

    RUMUS MATEMATIS:
        f(t) = integral_{xi_min}^{xi_max} F(xi) * exp(+i * 2 * pi * xi * t) dxi
    """
    clean = _validate_method(method)
    pts, samples, dxi = _resolve_grid_and_samples(source, xi_min, xi_max, n_subintervals, xi_grid, clean)

    m = len(pts) - 1
    if clean == "simpson":
        if m % 2 != 0:
            raise ValueError("Simpson 1/3 memerlukan jumlah subinterval genap.")
        weights = [1.0] + [4.0 if j % 2 == 1 else 2.0 for j in range(1, m)] + [1.0]
        scale = dxi / 3.0
    else:
        weights = [0.5] + [1.0] * (m - 1) + [0.5]
        scale = dxi

    weighted_samples = [w * s for w, s in zip(weights, samples)]
    two_pi = 2.0 * math.pi
    reconstructed: List[complex] = []

    for t_raw in t_values:
        t_val = float(t_raw)
        factor = two_pi * t_val
        acc = 0j
        # f(t) ~= scale * sum_j w_j * F(xi_j) * exp(+i * 2 * pi * xi_j * t)
        for xi_val, ws in zip(pts, weighted_samples):
            theta = factor * xi_val
            acc += ws * complex(math.cos(theta), math.sin(theta))
        reconstructed.append(acc * scale)
    return reconstructed


# ==============================================================================
# SPEKTRUM MAGNITUDO & FASE
# ==============================================================================
def magnitude_spectrum(spectrum: Sequence[ComplexLike]) -> List[float]:
    """
    Menghitung spektrum magnitudo |F(xi)| = sqrt(Re(F)^2 + Im(F)^2).
    """
    return [abs(complex(z)) for z in spectrum]


def phase_spectrum(spectrum: Sequence[ComplexLike], threshold: float = 1e-12) -> List[float]:
    """
    Menghitung spektrum fase atan2(Im(F), Re(F)) dalam radian.

    Komponen dengan magnitudo di bawah `threshold` diberi fase 0 agar terbebas
    dari derau numerik floating-point.
    """
    phases: List[float] = []
    for z_raw in spectrum:
        z = complex(z_raw)
        if abs(z) < threshold:
            phases.append(0.0)
        else:
            phases.append(math.atan2(z.imag, z.real))
    return phases


# ==============================================================================
# EMPAT PASANGAN CFT ANALITIS EKSAK
# ==============================================================================
def gaussian_pulse(t: float, alpha: float = 1.0) -> float:
    """
    Pulsa Gaussian domain waktu: f(t) = exp(-alpha * t^2), alpha > 0.
    """
    a = _validate_positive(alpha, "alpha")
    return math.exp(-a * float(t) * float(t))


def gaussian_cft_exact(xi: float, alpha: float = 1.0) -> complex:
    """
    Pasangan CFT eksak pulsa Gaussian.

    RUMUS MATEMATIS:
        F(xi) = sqrt(pi / alpha) * exp(-(pi^2 * xi^2) / alpha)
    """
    a = _validate_positive(alpha, "alpha")
    val = math.sqrt(math.pi / a) * math.exp(-(math.pi * math.pi * float(xi) * float(xi)) / a)
    return complex(val, 0.0)


def rect_pulse(t: float, width: float = 1.0) -> float:
    """
    Pulsa persegi simetris domain waktu: rect(t / T) dengan nilai tengah 0.5 di |t| = T/2.

    RUMUS MATEMATIS:
        rect(t / T) = 1    jika |t| < T/2
                    = 0.5  jika |t| = T/2
                    = 0    jika |t| > T/2
    """
    T = _validate_positive(width, "width")
    abs_t = abs(float(t))
    half_T = 0.5 * T
    tol = 1e-12 * T
    if abs(abs_t - half_T) <= tol:
        return 0.5
    return 1.0 if abs_t < half_T else 0.0


def rect_cft_exact(xi: float, width: float = 1.0) -> complex:
    """
    Pasangan CFT eksak pulsa persegi (fungsi sinc ternormalisasi).

    RUMUS MATEMATIS:
        F(xi) = T * sinc(T * xi) = T * sin(pi * T * xi) / (pi * T * xi)
    """
    T = _validate_positive(width, "width")
    arg = math.pi * T * float(xi)
    if abs(arg) < 1e-15:
        return complex(T, 0.0)
    return complex(T * (math.sin(arg) / arg), 0.0)


def exp_decay_one_sided(t: float, decay: float = 1.0) -> float:
    """
    Peluruhan eksponensial satu sisi (kausal): f(t) = exp(-a * t) * u(t), a > 0.

    Menggunakan konvensi titik tengah Dirichlet u(0) = 0.5 untuk akurasi kuadratur.
    """
    a = _validate_positive(decay, "decay")
    t_val = float(t)
    if abs(t_val) <= 1e-14:
        return 0.5
    if t_val < 0.0:
        return 0.0
    return math.exp(-a * t_val)


def exp_decay_one_sided_cft_exact(xi: float, decay: float = 1.0) -> complex:
    """
    Pasangan CFT eksak peluruhan eksponensial satu sisi (respons filter RC).

    RUMUS MATEMATIS:
        F(xi) = 1 / (a + i * 2 * pi * xi)
    """
    a = _validate_positive(decay, "decay")
    return 1.0 / complex(a, 2.0 * math.pi * float(xi))


def exp_decay_two_sided(t: float, decay: float = 1.0) -> float:
    """
    Peluruhan eksponensial dua sisi (simetris): f(t) = exp(-a * |t|), a > 0.
    """
    a = _validate_positive(decay, "decay")
    return math.exp(-a * abs(float(t)))


def exp_decay_two_sided_cft_exact(xi: float, decay: float = 1.0) -> complex:
    """
    Pasangan CFT eksak eksponensial dua sisi (spektrum Lorentzian).

    RUMUS MATEMATIS:
        F(xi) = (2 * a) / (a^2 + (2 * pi * xi)^2)
    """
    a = _validate_positive(decay, "decay")
    w = 2.0 * math.pi * float(xi)
    return complex((2.0 * a) / (a * a + w * w), 0.0)


# ==============================================================================
# KONVOLUSI KONTINU, TEOREMA PLANCHEREL, DAN PRINSIP KETIDAKPASTIAN
# ==============================================================================
def convolve_continuous(
    f_func: SignalFunc,
    g_func: SignalFunc,
    t_values: Iterable[float],
    tau_min: float,
    tau_max: float,
    n_subintervals: int = 800,
    method: str = "simpson",
) -> List[complex]:
    """
    Menghitung konvolusi kontinu (f * g)(t) secara numerik dengan kuadratur mandiri.

    RUMUS MATEMATIS:
        (f * g)(t) = integral_{tau_min}^{tau_max} f(tau) * g(t - tau) dtau
    """
    clean = _validate_method(method)
    if clean == "simpson" and n_subintervals % 2 != 0:
        raise ValueError("Simpson 1/3 membutuhkan n_subintervals genap.")
    tau_grid, dtau = uniform_grid(tau_min, tau_max, n_subintervals)
    f_tau = [complex(f_func(tau)) for tau in tau_grid]

    output: List[complex] = []
    for t_raw in t_values:
        t_val = float(t_raw)
        integrand = [fv * complex(g_func(t_val - tau)) for fv, tau in zip(f_tau, tau_grid)]
        output.append(_integrate_samples(integrand, dtau, clean))
    return output


def verify_plancherel(
    t_grid: Sequence[float],
    f_samples: Sequence[ComplexLike],
    xi_grid: Sequence[float],
    f_hat_samples: Sequence[ComplexLike],
    method: str = "simpson",
) -> Dict[str, float]:
    """
    Memverifikasi Teorema Plancherel / Parseval untuk konservasi energi sinyal.

    RUMUS MATEMATIS:
        E_waktu     = integral |f(t)|^2 dt
        E_frekuensi = integral |F(xi)|^2 dxi
        E_waktu     = E_frekuensi
    """
    if len(t_grid) != len(f_samples) or len(xi_grid) != len(f_hat_samples):
        raise ValueError("Panjang grid dan sampel harus cocok.")
    dt = float(t_grid[1]) - float(t_grid[0])
    dxi = float(xi_grid[1]) - float(xi_grid[0])

    e_time = _integrate_samples([abs(complex(v)) ** 2 for v in f_samples], dt, method).real
    e_freq = _integrate_samples([abs(complex(v)) ** 2 for v in f_hat_samples], dxi, method).real
    abs_diff = abs(e_time - e_freq)
    rel_err = abs_diff / e_time if e_time > 0.0 else 0.0

    return {
        "time_energy": e_time,
        "freq_energy": e_freq,
        "abs_diff": abs_diff,
        "relative_error": rel_err,
    }


def compute_uncertainty_product(
    t_grid: Sequence[float],
    f_samples: Sequence[ComplexLike],
    xi_grid: Sequence[float],
    f_hat_samples: Sequence[ComplexLike],
    method: str = "simpson",
) -> Dict[str, float]:
    """
    Menghitung sebaran waktu Delta_t, sebaran frekuensi Delta_xi, dan produk ketidakpastiannya.

    RUMUS MATEMATIS:
        Delta_t  = sqrt( integral (t - t_bar)^2 |f(t)|^2 dt / integral |f(t)|^2 dt )
        Delta_xi = sqrt( integral (xi - xi_bar)^2 |F(xi)|^2 dxi / integral |F(xi)|^2 dxi )
        Batas bawah Heisenberg-Gabor: Delta_t * Delta_xi >= 1 / (4 * pi)
    """
    dt = float(t_grid[1]) - float(t_grid[0])
    dxi = float(xi_grid[1]) - float(xi_grid[0])

    p_t = [abs(complex(v)) ** 2 for v in f_samples]
    p_xi = [abs(complex(v)) ** 2 for v in f_hat_samples]

    e_t = _integrate_samples(p_t, dt, method).real
    e_xi = _integrate_samples(p_xi, dxi, method).real
    if e_t <= 0.0 or e_xi <= 0.0:
        raise ValueError("Energi sinyal harus positif untuk menghitung ketidakpastian.")

    t_mean = _integrate_samples([t * p for t, p in zip(t_grid, p_t)], dt, method).real / e_t
    xi_mean = _integrate_samples([x * p for x, p in zip(xi_grid, p_xi)], dxi, method).real / e_xi

    var_t = _integrate_samples([((t - t_mean) ** 2) * p for t, p in zip(t_grid, p_t)], dt, method).real / e_t
    var_xi = _integrate_samples([((x - xi_mean) ** 2) * p for x, p in zip(xi_grid, p_xi)], dxi, method).real / e_xi

    delta_t = math.sqrt(max(var_t, 0.0))
    delta_xi = math.sqrt(max(var_xi, 0.0))
    return {
        "delta_t": delta_t,
        "delta_xi": delta_xi,
        "product": delta_t * delta_xi,
        "lower_bound": 1.0 / (4.0 * math.pi),
    }


def compute_error_metrics(
    approx: Sequence[ComplexLike],
    reference: Sequence[ComplexLike],
) -> Dict[str, float]:
    """
    Menghitung MSE, RMSE, dan galat absolut maksimum antara dua vektor kompleks/real.
    """
    if len(approx) != len(reference) or len(approx) == 0:
        raise ValueError("Panjang vektor aproksimasi dan referensi harus sama dan tak kosong.")
    diffs = [abs(complex(a) - complex(r)) for a, r in zip(approx, reference)]
    mse = sum(d * d for d in diffs) / len(diffs)
    return {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "max_abs_error": max(diffs),
    }


if __name__ == "__main__":
    # Verifikasi cepat pasangan CFT pulsa Gaussian
    xi_demo, _ = uniform_grid(-3.0, 3.0, 60)
    num = cft_numerical(lambda t: gaussian_pulse(t, 2.0), xi_demo, -6.0, 6.0, n_subintervals=600)
    exact = [gaussian_cft_exact(x, 2.0) for x in xi_demo]
    err = compute_error_metrics(num, exact)
    print(f"[INFO] CFT Math Library siap | Gaussian RMSE = {err['rmse']:.3e}")
