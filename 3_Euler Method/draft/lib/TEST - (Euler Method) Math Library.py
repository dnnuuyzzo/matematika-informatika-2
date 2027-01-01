"""
Unit Test Resmi untuk Pustaka Matematika Metode Euler (unittest).

Pengujian mencakup:
1. Verifikasi akurasi terhadap solusi analitik PDB peluruhan eksponensial & PDB linear non-homogen.
2. Estimasi orde konvergensi empiris p ≈ 1.0 (Explicit & Backward Euler) serta p ≈ 2.0 (Modified Euler).
3. Uji stabilitas A-stable Backward Euler pada persamaan stiff dy/dx = -20y di luar batas stabilitas Explicit.
4. Uji sistem PDB 2D osilator harmonik: Explicit vs Symplectic Euler (konservasi energi) & Modified Euler.
5. Validasi penanganan kesalahan input ValueError (h <= 0, x_end <= x0, metode tidak dikenal, dll.).
"""

import importlib
import math
import sys
import unittest
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

euler = importlib.import_module("LIBRARY - (Euler Method) Math Library")


class TestEulerMethodMathLibrary(unittest.TestCase):
    """Kumpulan pengujian otomatis untuk seluruh fungsi pustaka Metode Euler."""

    def test_analytic_accuracy_exponential_and_nonhomogeneous(self) -> None:
        """Memverifikasi akurasi solusi Euler terhadap solusi analitik eksak."""
        # Kasus 1: y' = -y, y(0) = 1 -> y(x) = exp(-x)
        f_exp = lambda x, y: -y
        exact_exp = lambda x: math.exp(-x)
        xs_e, ys_e = euler.solve_ode_euler(f_exp, 0.0, 1.0, 1.0, 0.005, method="explicit")
        xs_b, ys_b = euler.solve_ode_euler(f_exp, 0.0, 1.0, 1.0, 0.005, method="backward")
        m_exp = euler.compute_error_metrics([exact_exp(x) for x in xs_e], ys_e)
        m_bck = euler.compute_error_metrics([exact_exp(x) for x in xs_b], ys_b)
        self.assertLess(m_exp["max_error"], 2e-3)
        self.assertLess(m_bck["max_error"], 2e-3)

        # Kasus 2: y' = -y + sin(x), y(0) = 1 -> y(x) = 0.5*(sin(x) - cos(x) + 3*exp(-x))
        f_sin = lambda x, y: -y + math.sin(x)
        exact_sin = lambda x: 0.5 * (math.sin(x) - math.cos(x) + 3.0 * math.exp(-x))
        xs_s, ys_s = euler.solve_ode_euler(f_sin, 0.0, 1.0, 2.0, 0.01, method="explicit")
        self.assertLess(abs(ys_s[-1] - exact_sin(xs_s[-1])), 1e-2)

    def test_convergence_orders(self) -> None:
        """Memverifikasi orde konvergensi empiris p ≈ 1.0 (Explicit/Backward) dan p ≈ 2.0 (Modified)."""
        f_exp = lambda x, y: -y
        exact_exp = lambda x: math.exp(-x)
        hs = [0.2, 0.1, 0.05, 0.025]

        err_exp, err_bck, err_mod = [], [], []
        for h in hs:
            xs_e, ys_e = euler.solve_ode_euler(f_exp, 0.0, 1.0, 1.0, h, method="explicit")
            xs_b, ys_b = euler.solve_ode_euler(f_exp, 0.0, 1.0, 1.0, h, method="backward")
            xs_m, ys_m = euler.solve_ode_euler(f_exp, 0.0, 1.0, 1.0, h, method="modified")
            err_exp.append(abs(ys_e[-1] - exact_exp(xs_e[-1])))
            err_bck.append(abs(ys_b[-1] - exact_exp(xs_b[-1])))
            err_mod.append(abs(ys_m[-1] - exact_exp(xs_m[-1])))

        order_exp = euler.estimate_convergence_order(hs, err_exp)
        order_bck = euler.estimate_convergence_order(hs, err_bck)
        order_mod = euler.estimate_convergence_order(hs, err_mod)

        self.assertTrue(0.88 < order_exp < 1.12, f"Orde Explicit Euler diharapkan ~1.0, diperoleh {order_exp:.3f}")
        self.assertTrue(0.88 < order_bck < 1.12, f"Orde Backward Euler diharapkan ~1.0, diperoleh {order_bck:.3f}")
        self.assertTrue(1.88 < order_mod < 2.12, f"Orde Modified Euler diharapkan ~2.0, diperoleh {order_mod:.3f}")

    def test_backward_stability_on_stiff_ode(self) -> None:
        """Memverifikasi Backward Euler stabil (A-stable) saat Explicit Euler meledak pada PDB stiff."""
        # dy/dx = -20y, h = 0.2 => |1 + h*lambda| = |1 - 4| = 3 > 1 (Explicit divergen!)
        f_stiff = lambda x, y: -20.0 * y
        _, ys_exp = euler.solve_ode_euler(f_stiff, 0.0, 1.0, 2.0, 0.2, method="explicit")
        _, ys_bck = euler.solve_ode_euler(f_stiff, 0.0, 1.0, 2.0, 0.2, method="backward")

        self.assertGreater(abs(ys_exp[-1]), 100.0)
        self.assertGreaterEqual(ys_bck[-1], 0.0)
        self.assertLess(ys_bck[-1], 1e-4)

        # Verifikasi faktor amplifikasi stabilitas
        amp_exp = abs(euler.euler_amplification_factor(0.2, -20.0, "explicit"))
        amp_bck = abs(euler.euler_amplification_factor(0.2, -20.0, "backward"))
        self.assertGreater(amp_exp, 1.0)
        self.assertLess(amp_bck, 1.0)

    def test_2d_harmonic_oscillator_and_symplectic_energy(self) -> None:
        """Menguji sistem 2D osilator harmonik: drift energi Explicit vs konservasi Symplectic Euler."""
        f_sys = lambda t, s: [s[1], -s[0]]
        h = 0.05
        t_end = 4.0 * math.pi

        _, states_exp = euler.solve_system_euler(f_sys, 0.0, [1.0, 0.0], t_end, h, modified=False)
        _, states_mod = euler.solve_system_euler(f_sys, 0.0, [1.0, 0.0], t_end, h, modified=True)
        _, states_sym = euler.solve_symplectic_euler(
            f_pos=lambda t, p: p, f_vel=lambda t, q: -q, t0=0.0, q0=1.0, p0=0.0, t_end=t_end, h=h
        )

        # Energi awal E(0) = 0.5*(1^2 + 0^2) = 0.5
        e_exp_end = 0.5 * (states_exp[-1][0] ** 2 + states_exp[-1][1] ** 2)
        e_sym_end = 0.5 * (states_sym[-1][0] ** 2 + states_sym[-1][1] ** 2)

        # Explicit Euler mengalami pertumbuhan energi monoton: E_n = (1 + h^2)^n * E_0
        self.assertGreater(e_exp_end, 0.8)
        # Symplectic Euler menjaga energi sangat dekat dengan 0.5
        self.assertLess(abs(e_sym_end - 0.5), 0.03)
        # Modified Euler akurat pada posisi akhir cos(4*pi) = 1.0
        self.assertLess(abs(states_mod[-1][0] - 1.0), 2e-2)

    def test_invalid_inputs_raise_value_error(self) -> None:
        """Memverifikasi penanganan kesalahan input (h <= 0, x_end <= x0, metode tidak valid, dll.)."""
        f = lambda x, y: -y
        with self.assertRaises(ValueError):
            euler.solve_ode_euler(f, 0.0, 1.0, 1.0, h=0.0)
        with self.assertRaises(ValueError):
            euler.solve_ode_euler(f, 0.0, 1.0, 1.0, h=-0.1)
        with self.assertRaises(ValueError):
            euler.solve_ode_euler(f, 2.0, 1.0, 1.0, h=0.1)
        with self.assertRaises(ValueError):
            euler.solve_ode_euler(f, 0.0, 1.0, 1.0, h=0.1, method="rk99")
        with self.assertRaises(ValueError):
            euler.solve_system_euler(lambda t, s: s, 0.0, [], 1.0, h=0.1)
        with self.assertRaises(ValueError):
            euler.compute_error_metrics([1.0, 2.0], [1.0])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestEulerMethodMathLibrary)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    print("[PASS] Seluruh unit test Euler Method Math Library berhasil.")
