"""Pengujian Unit Pustaka Matematis Mandiri: Metode Newton-Raphson.

Memverifikasi kebenaran rumus fungsi anuitas, turunan analitik vs beda pusat,
konvergensi akar kuadratik Newton-Raphson, hasil suku bunga bulanan dan efektif
tahunan pada skema kredit 12, 24, dan 36 bulan, metode pembanding Bisection &
Secant, serta validasi penanganan error input.
"""

from __future__ import annotations

import importlib
import math
import sys
import unittest
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

nr = importlib.import_module("LIBRARY - (Newton-Raphson Method) Math Library")


class TestNewtonRaphsonMathLibrary(unittest.TestCase):
    """Kumpulan pengujian otomatis untuk fungsi-fungsi inti Newton-Raphson."""

    def test_root_polynomial_and_quadratic_convergence(self) -> None:
        """Menguji ketepatan akar x^2 - 2 = 0 (akar = sqrt(2)) dan kecepatan konvergensi."""
        root, hist = nr.newton_raphson_root(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5, tol=1e-12)
        self.assertAlmostEqual(root, math.sqrt(2.0), places=11)
        self.assertLessEqual(len(hist), 5)

        root_num, _ = nr.newton_raphson_root(lambda x: x * x - 2.0, None, 1.5, tol=1e-10)
        self.assertAlmostEqual(root_num, math.sqrt(2.0), places=9)

    def test_annuity_derivative_vs_numerical(self) -> None:
        """Memastikan turunan analitik f'(j) cocok dengan turunan numerik beda pusat."""
        pv, pay, n = 17_930_000.0, 1_411_000.0, 24
        for j in [0.02, 0.04, 0.06, 0.08]:
            ana = nr.annuity_derivative(j, pv, pay, n)
            num = nr.numerical_derivative(lambda r: nr.annuity_function(r, pv, pay, n), j)
            self.assertAlmostEqual(ana, num, places=6)

    def test_credit_interest_three_tenors(self) -> None:
        """Menguji perhitungan suku bunga kredit 12, 24, dan 36 bulan beserta verifikasi PV."""
        pv = 17_930_000.0
        cases = [
            (12, 2_007_000.0, 0.049895, 0.048598),
            (24, 1_411_000.0, 0.056630, 0.058650),
            (36, 930_000.0, 0.036990, 0.038600),
        ]
        for tenor, payment, guess, expected_j in cases:
            res = nr.solve_credit_interest(pv, payment, tenor, j0=guess, tol=1e-6)
            self.assertAlmostEqual(res["bunga_bulanan"], expected_j, delta=5e-5)
            self.assertLess(res["selisih_pv"], 10.0)
            self.assertLessEqual(res["jumlah_iterasi"], 5)

    def test_effective_annual_rate_and_present_value(self) -> None:
        """Menguji konversi bunga bulanan ke tahunan dan kesesuaian rumus Present Value."""
        i_36 = nr.effective_annual_rate(0.03860, 12)
        self.assertAlmostEqual(i_36, 0.5754, delta=1e-3)
        pv_check = nr.annuity_present_value(0.0, 1_000_000.0, 12)
        self.assertAlmostEqual(pv_check, 12_000_000.0, places=6)

    def test_bisection_and_secant_consistency(self) -> None:
        """Memastikan Bisection dan Secant menghasilkan akar yang sama dengan Newton-Raphson."""
        pv, pay, n = 17_930_000.0, 930_000.0, 36
        f = lambda j: nr.annuity_function(j, pv, pay, n)
        r_nr, h_nr = nr.newton_raphson_root(f, lambda j: nr.annuity_derivative(j, pv, pay, n), 0.03699, tol=1e-8)
        r_sec, h_sec = nr.secant_method(f, 0.02, 0.05, tol=1e-8)
        r_bis, h_bis = nr.bisection_method(f, 0.01, 0.10, tol=1e-8)

        self.assertAlmostEqual(r_nr, r_sec, places=7)
        self.assertAlmostEqual(r_nr, r_bis, places=7)
        self.assertLess(len(h_nr), len(h_bis))
        self.assertLess(len(h_sec), len(h_bis))

    def test_validation_and_zero_derivative(self) -> None:
        """Menguji penanganan error input tidak valid dan turunan bernilai nol."""
        with self.assertRaises(ZeroDivisionError):
            nr.newton_raphson_root(lambda x: x * x + 1.0, lambda x: 2.0 * x, 0.0)
        with self.assertRaises(ValueError):
            nr.annuity_function(0.05, -1000.0, 500.0, 12)
        with self.assertRaises(ValueError):
            nr.bisection_method(lambda x: x * x + 1.0, -1.0, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
