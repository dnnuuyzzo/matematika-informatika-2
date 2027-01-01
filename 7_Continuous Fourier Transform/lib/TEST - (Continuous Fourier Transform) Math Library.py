"""
Unit Test untuk Library Matematis Transformasi Fourier Kontinu (Python unittest).

Menguji seluruh sifat dan operasi inti pada `LIBRARY - (Continuous Fourier Transform) Math Library.py`:
1. Pasangan CFT analitis eksak: Gaussian, Rect->Sinc, Eksponensial 1-sisi, Eksponensial 2-sisi.
2. Sifat linearitas: F{c1*f + c2*g} = c1*F{f} + c2*F{g}.
3. Sifat pergeseran waktu: F{f(t - t0)} = exp(-i*2*pi*xi*t0) * F{f}(xi).
4. Sifat penskalaan waktu: F{f(a*t)} = (1/|a|) * F{f}(xi / a).
5. Rekonstruksi Invers CFT: F^{-1}{F{f}} ~= f(t).
6. Teorema Konvolusi: F{f * g} = F{f} * F{g}.
7. Teorema Plancherel / Parseval dan batas ketidakpastian Heisenberg-Gabor.
8. Validasi parameter masukan.
"""

from __future__ import annotations

import cmath
import importlib
import math
import sys
import unittest
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

cft = importlib.import_module("LIBRARY - (Continuous Fourier Transform) Math Library")


class TestContinuousFourierTransformLibrary(unittest.TestCase):
    """Pengujian unit komprehensif untuk Continuous Fourier Transform Math Library."""

    def test_exact_pair_gaussian(self) -> None:
        """Memverifikasi CFT numerik pulsa Gaussian terhadap solusi eksak."""
        alpha = 2.0
        xi_vals, _ = cft.uniform_grid(-4.0, 4.0, 80)
        num = cft.cft_numerical(
            lambda t: cft.gaussian_pulse(t, alpha),
            xi_vals,
            t_min=-6.0,
            t_max=6.0,
            n_subintervals=800,
            method="simpson",
        )
        exact = [cft.gaussian_cft_exact(xi, alpha) for xi in xi_vals]
        metrics = cft.compute_error_metrics(num, exact)
        self.assertLess(metrics["max_abs_error"], 1e-8)

    def test_exact_pair_rect_sinc(self) -> None:
        """Memverifikasi CFT numerik pulsa persegi terhadap T*sinc(T*xi)."""
        width = 2.0
        xi_vals, _ = cft.uniform_grid(-3.0, 3.0, 60)
        # Batas [-5, 5] dengan 2000 subinterval menempatkan t = +-1 tepat pada simpul genap
        num = cft.cft_numerical(
            lambda t: cft.rect_pulse(t, width),
            xi_vals,
            t_min=-5.0,
            t_max=5.0,
            n_subintervals=2000,
            method="simpson",
        )
        exact = [cft.rect_cft_exact(xi, width) for xi in xi_vals]
        metrics = cft.compute_error_metrics(num, exact)
        self.assertLess(metrics["max_abs_error"], 1e-7)

    def test_exact_pair_exp_one_sided(self) -> None:
        """Memverifikasi CFT numerik eksponensial satu sisi terhadap 1/(a + i*2*pi*xi)."""
        a = 2.5
        xi_vals, _ = cft.uniform_grid(-3.0, 3.0, 60)
        num = cft.cft_numerical(
            lambda t: cft.exp_decay_one_sided(t, a),
            xi_vals,
            t_min=-10.0,
            t_max=10.0,
            n_subintervals=2400,
            method="simpson",
        )
        exact = [cft.exp_decay_one_sided_cft_exact(xi, a) for xi in xi_vals]
        metrics = cft.compute_error_metrics(num, exact)
        self.assertLess(metrics["max_abs_error"], 1e-6)

    def test_exact_pair_exp_two_sided(self) -> None:
        """Memverifikasi CFT numerik eksponensial dua sisi terhadap 2a/(a^2 + (2*pi*xi)^2)."""
        a = 2.0
        xi_vals, _ = cft.uniform_grid(-3.0, 3.0, 60)
        num = cft.cft_numerical(
            lambda t: cft.exp_decay_two_sided(t, a),
            xi_vals,
            t_min=-12.0,
            t_max=12.0,
            n_subintervals=2400,
            method="simpson",
        )
        exact = [cft.exp_decay_two_sided_cft_exact(xi, a) for xi in xi_vals]
        metrics = cft.compute_error_metrics(num, exact)
        self.assertLess(metrics["max_abs_error"], 1e-6)

    def test_linearity_time_shift_and_time_scaling(self) -> None:
        """Menguji sifat linearitas, pergeseran waktu, dan penskalaan waktu CFT."""
        xi_vals, _ = cft.uniform_grid(-3.0, 3.0, 40)
        f = lambda t: cft.gaussian_pulse(t, 1.5)
        g = lambda t: cft.gaussian_pulse(t, 3.0)

        # 1) Linearitas: F{c1*f + c2*g} = c1*F{f} + c2*F{g}
        c1, c2 = 2.2, -1.3
        lhs_lin = cft.cft_numerical(lambda t: c1 * f(t) + c2 * g(t), xi_vals, -6.0, 6.0, 600)
        f_hat = cft.cft_numerical(f, xi_vals, -6.0, 6.0, 600)
        g_hat = cft.cft_numerical(g, xi_vals, -6.0, 6.0, 600)
        rhs_lin = [c1 * fh + c2 * gh for fh, gh in zip(f_hat, g_hat)]
        self.assertLess(cft.compute_error_metrics(lhs_lin, rhs_lin)["max_abs_error"], 1e-10)

        # 2) Pergeseran waktu: F{f(t - t0)} = exp(-i*2*pi*xi*t0) * F{f}(xi)
        t0 = 0.75
        lhs_shift = cft.cft_numerical(lambda t: f(t - t0), xi_vals, -7.0, 7.0, 800)
        rhs_shift = [fh * cmath.exp(complex(0.0, -2.0 * math.pi * xi * t0)) for fh, xi in zip(f_hat, xi_vals)]
        self.assertLess(cft.compute_error_metrics(lhs_shift, rhs_shift)["max_abs_error"], 1e-8)

        # 3) Penskalaan waktu: F{f(a*t)} = (1/|a|) * F{f}(xi / a)
        scale = 2.0
        lhs_scale = cft.cft_numerical(lambda t: f(scale * t), xi_vals, -6.0, 6.0, 800)
        rhs_scale = [(1.0 / abs(scale)) * cft.gaussian_cft_exact(xi / scale, 1.5) for xi in xi_vals]
        self.assertLess(cft.compute_error_metrics(lhs_scale, rhs_scale)["max_abs_error"], 1e-8)

    def test_icft_reconstruction_and_plancherel_and_uncertainty(self) -> None:
        """Menguji rekonstruksi ICFT, Teorema Plancherel, dan batas ketidakpastian Gaussian."""
        alpha = 2.0
        t_grid, _ = cft.uniform_grid(-5.0, 5.0, 400)
        xi_grid, _ = cft.uniform_grid(-4.0, 4.0, 400)

        f_samples = [cft.gaussian_pulse(t, alpha) for t in t_grid]
        f_hat = cft.cft_numerical(f_samples, xi_grid, t_grid=t_grid, method="simpson")
        f_rec = cft.icft_numerical(f_hat, t_grid, xi_grid=xi_grid, method="simpson")

        rec_err = cft.compute_error_metrics(f_rec, f_samples)
        self.assertLess(rec_err["rmse"], 1e-7)

        planch = cft.verify_plancherel(t_grid, f_samples, xi_grid, f_hat, method="simpson")
        self.assertLess(planch["relative_error"], 1e-7)

        unc = cft.compute_uncertainty_product(t_grid, f_samples, xi_grid, f_hat, method="simpson")
        # Pulsa Gaussian mencapai batas bawah minimum 1/(4*pi) secara eksak
        self.assertAlmostEqual(unc["product"], unc["lower_bound"], places=6)

    def test_convolution_theorem(self) -> None:
        """Memverifikasi Teorema Konvolusi: (f * g)(t) == F^{-1}{F{f} * F{g}}(t)."""
        f = lambda t: cft.gaussian_pulse(t, 1.0)
        g = lambda t: cft.gaussian_pulse(t, 2.0)
        t_eval, _ = cft.uniform_grid(-3.0, 3.0, 60)
        xi_grid, _ = cft.uniform_grid(-4.0, 4.0, 320)

        conv_time = cft.convolve_continuous(f, g, t_eval, -6.0, 6.0, n_subintervals=400, method="simpson")
        f_hat = cft.cft_numerical(f, xi_grid, -6.0, 6.0, n_subintervals=400, method="simpson")
        g_hat = cft.cft_numerical(g, xi_grid, -6.0, 6.0, n_subintervals=400, method="simpson")
        prod_hat = [a * b for a, b in zip(f_hat, g_hat)]
        conv_freq = cft.icft_numerical(prod_hat, t_eval, xi_grid=xi_grid, method="simpson")

        # Solusi analitis eksak: (exp(-t^2) * exp(-2t^2))(t) = sqrt(pi/3) * exp(-(2/3) t^2)
        exact = [math.sqrt(math.pi / 3.0) * math.exp(-(2.0 / 3.0) * t * t) for t in t_eval]
        self.assertLess(cft.compute_error_metrics(conv_time, exact)["max_abs_error"], 1e-6)
        self.assertLess(cft.compute_error_metrics(conv_freq, exact)["max_abs_error"], 1e-6)

    def test_input_validation(self) -> None:
        """Memastikan parameter tak valid ditolak dengan ValueError."""
        with self.assertRaises(ValueError):
            cft.gaussian_pulse(0.0, alpha=-1.0)
        with self.assertRaises(ValueError):
            cft.rect_pulse(0.0, width=0.0)
        with self.assertRaises(ValueError):
            cft.uniform_grid(2.0, 1.0, 10)
        with self.assertRaises(ValueError):
            cft.integrate_simpson_complex([1.0, 2.0, 3.0, 4.0], 0.1)
        with self.assertRaises(ValueError):
            cft.cft_numerical(lambda t: t, [0.0], -1.0, 1.0, method="invalid")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestContinuousFourierTransformLibrary)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    print("[PASS] Seluruh unit test Python untuk Continuous Fourier Transform Math Library berhasil.")
