"""
Pengujian Unit (unittest) untuk Library Matematis Mandiri Metode Runge-Kutta (RK4).

Menguji seluruh sifat matematis dan fisis inti:
1. RK4 eksak hingga galat mesin untuk polinomial berderajat <= 4.
2. Pembuktian orde konvergensi empiris Euler (p ~= 1), RK2 (p ~= 2),
   RK3 (p ~= 3), dan RK4 (p ~= 4).
3. Kecocokan lintasan proyektil ideal RK4 terhadap rumus analitik eksak
   (jarak R, tinggi maksimum H_max, waktu tempuh T, dan kurva lintasan) < 1e-6.
4. Sifat simetri sudut komplementer (30 deg & 60 deg) dan optimalitas 45 deg di vakum.
5. Dampak hambatan udara kuadratik non-linear selalu memperpendek jarak & menurunkan puncak.
6. Penanganan kesalahan validasi masukan.
"""

from __future__ import annotations

import importlib
import math
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

rk = importlib.import_module("LIBRARY - (Runge-Kutta Method) Math Library")


class TestRungeKuttaMathLibrary(unittest.TestCase):
    """Suite pengujian unit untuk library matematis Runge-Kutta Orde 4."""

    def test_rk4_exact_for_degree_4_polynomial(self) -> None:
        """RK4 harus eksak hingga galat mesin untuk solusi polinomial derajat <= 4."""
        # y' = 4x^3 - 3x^2 + 2x - 1, y(0) = 5 -> y(x) = x^4 - x^3 + x^2 - x + 5
        f = lambda x, y: 4.0 * x**3 - 3.0 * x**2 + 2.0 * x - 1.0
        exact = lambda x: x**4 - x**3 + x**2 - x + 5.0
        xs, ys = rk.solve_ode_scalar(f, 0.0, 5.0, 2.0, 0.5, method="rk4")
        max_err = max(abs(y - exact(x)) for x, y in zip(xs, ys))
        self.assertLess(max_err, 1e-12)

    def test_empirical_convergence_orders_euler_rk2_rk3_rk4(self) -> None:
        """Orde konvergensi empiris harus cocok p ~= 1, 2, 3, 4 untuk Euler/RK2/RK3/RK4."""
        f = lambda x, y: -1.5 * y
        y_exact = math.exp(-3.0)
        hs = [0.2, 0.1, 0.05, 0.025]
        expected_orders = {"euler": 1.0, "rk2": 2.0, "rk3": 3.0, "rk4": 4.0}

        for method, target_p in expected_orders.items():
            errs = []
            for h in hs:
                _, ys = rk.solve_ode_scalar(f, 0.0, 1.0, 2.0, h, method=method)
                errs.append(abs(ys[-1] - y_exact))
            est = rk.estimate_convergence_order(hs, errs)
            self.assertAlmostEqual(
                est["loglog_slope"],
                target_p,
                delta=0.15,
                msg=f"Orde {method} meleset: {est['loglog_slope']}",
            )

    def test_single_step_projectile_example(self) -> None:
        """Verifikasi satu langkah RK4 proyektil v0=20 m/s, sudut 45 deg, dt=0.01 s."""
        rad = math.radians(45.0)
        y0 = [0.0, 0.0, 20.0 * math.cos(rad), 20.0 * math.sin(rad)]
        f_sys = lambda t, s: rk.projectile_ode(t, s, g=9.8, drag_over_m=0.0)
        s1 = rk.rk4_system_step(f_sys, 0.0, y0, 0.01)
        exact1 = rk.exact_projectile_state(0.01, 20.0, 45.0, g=9.8)
        for num_v, ex_v in zip(s1, exact1):
            self.assertAlmostEqual(num_v, ex_v, places=12)

    def test_ideal_projectile_matches_analytical_solution(self) -> None:
        """Simulasi proyektil ideal RK4 harus cocok dengan rumus eksak hingga < 1e-6."""
        for v0 in [20.0, 30.0, 40.0]:
            for angle in [30.0, 45.0, 60.0]:
                sim = rk.simulate_projectile(v0, angle, h=0.01, g=9.8, drag_over_m=0.0, method="rk4")
                ex = rk.exact_projectile_metrics(v0, angle, g=9.8)

                self.assertLess(abs(sim["range_m"] - ex["range_m"]), 1e-6)
                self.assertLess(abs(sim["max_height_m"] - ex["max_height_m"]), 1e-6)
                self.assertLess(abs(sim["flight_time_s"] - ex["flight_time_s"]), 1e-6)

                # Cek seluruh titik lintasan terhadap solusi analitik
                y_true = [rk.exact_projectile_state(t, v0, angle, g=9.8)[1] for t in sim["t"]]
                met = rk.compute_error_metrics(y_true, sim["y"])
                self.assertLess(met["max_err"], 1e-6)

    def test_ideal_symmetry_and_45_degree_optimality(self) -> None:
        """Pada medan ideal, sudut 30 & 60 derajat menghasilkan jarak sama dan 45 deg maksimum."""
        s30 = rk.simulate_projectile(30.0, 30.0, h=0.01, drag_over_m=0.0)
        s45 = rk.simulate_projectile(30.0, 45.0, h=0.01, drag_over_m=0.0)
        s60 = rk.simulate_projectile(30.0, 60.0, h=0.01, drag_over_m=0.0)

        self.assertAlmostEqual(s30["range_m"], s60["range_m"], places=6)
        self.assertGreater(s45["range_m"], s30["range_m"])
        self.assertGreater(s60["max_height_m"], s45["max_height_m"])
        self.assertGreater(s45["max_height_m"], s30["max_height_m"])

    def test_nonlinear_air_drag_reduces_range_and_height(self) -> None:
        """Hambatan udara kuadratik non-linear harus selalu memperpendek jarak dan puncak."""
        ideal = rk.simulate_projectile(40.0, 45.0, h=0.01, drag_over_m=0.0)
        drag_low = rk.simulate_projectile(40.0, 45.0, h=0.01, drag_over_m=0.005)
        drag_high = rk.simulate_projectile(40.0, 45.0, h=0.01, drag_over_m=0.015)

        self.assertGreater(ideal["range_m"], drag_low["range_m"])
        self.assertGreater(drag_low["range_m"], drag_high["range_m"])
        self.assertGreater(ideal["max_height_m"], drag_low["max_height_m"])
        self.assertGreater(drag_low["max_height_m"], drag_high["max_height_m"])
        self.assertGreater(ideal["flight_time_s"], drag_high["flight_time_s"])

    def test_input_validation_raises_value_error(self) -> None:
        """Parameter tidak valid harus memicu ValueError."""
        f = lambda x, y: -y
        with self.assertRaises(ValueError):
            rk.solve_ode_scalar(f, 0.0, 1.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            rk.solve_ode_scalar(f, 0.0, 1.0, 1.0, 0.1, method="rk9")
        with self.assertRaises(ValueError):
            rk.simulate_projectile(-10.0, 45.0)
        with self.assertRaises(ValueError):
            rk.simulate_projectile(30.0, 90.0)
        with self.assertRaises(ValueError):
            rk.simulate_projectile(30.0, 45.0, drag_over_m=-0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
