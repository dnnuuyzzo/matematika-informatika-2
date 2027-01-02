"""
Pengujian Unit (unittest) untuk Library Matematis Mandiri Metode Heun.

Menguji seluruh fungsionalitas inti:
1. Ketepatan eksak pada polinomial kuadratik (metode berorde 2).
2. Kesetaraan bentuk umum RK2 (a_2 = 0.5) dengan langkah Heun.
3. Pembuktian orde konvergensi empiris p ~= 2.0 dibanding Euler p ~= 1.0.
4. Verifikasi solusi sistem osilator harmonik teredam pada 3 rezim redaman
   (underdamped, critically damped, overdamped) terhadap solusi analitik eksak.
5. Verifikasi konvergensi Metode Heun Iteratif (skalar dan sistem).
6. Verifikasi perhitungan energi mekanik dan metrik galat.
7. Penanganan kesalahan validasi input (h <= 0, interval terbalik, parameter negatif).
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

heun = importlib.import_module("LIBRARY - (Heun Method) Math Library")


class TestHeunMathLibrary(unittest.TestCase):
    """Suite pengujian unit untuk library matematis Metode Heun."""

    def test_exact_on_quadratic_polynomial(self) -> None:
        """Metode Heun (orde 2) harus eksak hingga galat mesin untuk solusi kuadratik."""
        # y' = 2t + 3, y(0) = 1 -> solusi eksak y(t) = t^2 + 3t + 1
        f = lambda t, y: 2.0 * t + 3.0
        exact = lambda t: t * t + 3.0 * t + 1.0
        ts, ys = heun.solve_ode_heun(f, 0.0, 1.0, 4.0, 0.5)
        max_err = max(abs(y - exact(t)) for t, y in zip(ts, ys))
        self.assertLess(max_err, 1e-12)

    def test_rk2_general_matches_heun_when_a2_half(self) -> None:
        """Bentuk umum RK2 dengan a2 = 0.5 harus identik dengan langkah Heun."""
        f = lambda t, y: -0.7 * y + math.sin(t)
        y_rk2 = heun.rk2_general_step(f, 0.3, 1.25, 0.1, a2=0.5)
        y_heun = heun.heun_scalar_step(f, 0.3, 1.25, 0.1)
        self.assertAlmostEqual(y_rk2, y_heun, places=14)

    def test_convergence_order_heun_vs_euler(self) -> None:
        """Orde konvergensi empiris Heun harus mendekati 2.0 dan Euler mendekati 1.0."""
        f = lambda t, y: -1.5 * y
        y_exact_end = math.exp(-3.0)
        hs = [0.2, 0.1, 0.05, 0.025, 0.0125]
        errs_heun = []
        errs_euler = []

        for h in hs:
            _, yh = heun.solve_ode_heun(f, 0.0, 1.0, 2.0, h)
            _, ye = heun.solve_ode_euler(f, 0.0, 1.0, 2.0, h)
            errs_heun.append(abs(yh[-1] - y_exact_end))
            errs_euler.append(abs(ye[-1] - y_exact_end))

        ord_heun = heun.estimate_convergence_order(hs, errs_heun)
        ord_euler = heun.estimate_convergence_order(hs, errs_euler)

        self.assertGreater(ord_heun["loglog_slope"], 1.95)
        self.assertLess(ord_heun["loglog_slope"], 2.15)
        self.assertGreater(ord_euler["loglog_slope"], 0.90)
        self.assertLess(ord_euler["loglog_slope"], 1.15)

    def test_three_damping_regimes_against_exact(self) -> None:
        """Sistem Heun harus mendekati solusi eksak pada ketiga rezim redaman."""
        m, k = 5.0, 26.8
        b_crit = 2.0 * math.sqrt(m * k)
        cases = [
            ("underdamped", 0.9),
            ("critically_damped", b_crit),
            ("overdamped", 35.0),
        ]

        for expected_regime, b in cases:
            regime, _ = heun.classify_damping_regime(m, k, b)
            self.assertEqual(regime, expected_regime)

            f_sys = lambda t, s, b_val=b: heun.damped_oscillator_ode(t, s, m, k, b_val)
            ts, states = heun.solve_system_heun(f_sys, 0.0, [0.8, 2.0], 3.0, 0.005)
            xs_num = [s[0] for s in states]
            vs_num = [s[1] for s in states]
            exact_pairs = [heun.exact_damped_oscillator(t, 0.8, 2.0, m, k, b) for t in ts]
            xs_ex = [p[0] for p in exact_pairs]
            vs_ex = [p[1] for p in exact_pairs]

            metrics_x = heun.compute_error_metrics(xs_ex, xs_num)
            metrics_v = heun.compute_error_metrics(vs_ex, vs_num)
            self.assertLess(metrics_x["max_abs_error"], 1e-3, msg=f"Gagal x pada {expected_regime}")
            self.assertLess(metrics_v["max_abs_error"], 5e-3, msg=f"Gagal v pada {expected_regime}")

    def test_single_step_manual_example(self) -> None:
        """Verifikasi satu langkah Heun sesuai contoh perhitungan manual m = 5 kg."""
        m, k, b = 5.0, 26.8, 0.9
        f_sys = lambda t, s: heun.damped_oscillator_ode(t, s, m, k, b)
        x1, v1 = heun.heun_system_step(f_sys, 0.0, [0.56, 10.0], 0.1)
        self.assertAlmostEqual(x1, 1.535992, places=8)
        self.assertAlmostEqual(v1, 9.25616144, places=8)

    def test_iterative_heun_scalar_and_system(self) -> None:
        """Metode Heun iteratif harus konvergen dan akurat untuk skalar maupun sistem."""
        f = lambda t, y: -2.0 * y
        ts, ys_iter, iters = heun.solve_ode_heun_iterative(f, 0.0, 1.0, 2.0, 0.1, tol=1e-12)
        self.assertTrue(all(it >= 1 for it in iters))
        exact_end = math.exp(-4.0)
        # Metode trapesium implisit (limit Heun iteratif) memiliki galat lebih kecil daripada Heun 1-korektor
        _, ys_std = heun.solve_ode_heun(f, 0.0, 1.0, 2.0, 0.1)
        self.assertLess(abs(ys_iter[-1] - exact_end), abs(ys_std[-1] - exact_end))

        # Uji sistem osilator iteratif
        f_sys = lambda t, s: heun.damped_oscillator_ode(t, s, 5.0, 26.8, 0.9)
        ts_s, states_it, iters_s = heun.solve_system_heun_iterative(
            f_sys, 0.0, [0.56, 10.0], 2.0, 0.05, tol=1e-10
        )
        x_ex, _ = heun.exact_damped_oscillator(ts_s[-1], 0.56, 10.0, 5.0, 26.8, 0.9)
        self.assertTrue(all(it >= 1 for it in iters_s))
        self.assertLess(abs(states_it[-1][0] - x_ex), 0.05)

    def test_mechanical_energy_decay(self) -> None:
        """Energi mekanik pada osilator teredam positif harus meluruh secara monoton."""
        m, k, b = 5.0, 26.8, 0.9
        f_sys = lambda t, s: heun.damped_oscillator_ode(t, s, m, k, b)
        _, states = heun.solve_system_heun(f_sys, 0.0, [0.56, 10.0], 5.0, 0.01)
        energies = [heun.mechanical_energy(s[0], s[1], m, k) for s in states]
        self.assertGreater(energies[0], energies[-1])
        self.assertGreater(energies[-1], 0.0)

    def test_invalid_inputs_raise_value_error(self) -> None:
        """Parameter tidak valid seperti h <= 0 atau m <= 0 harus memicu ValueError."""
        f = lambda t, y: -y
        with self.assertRaises(ValueError):
            heun.heun_scalar_step(f, 0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            heun.solve_ode_heun(f, 0.0, 1.0, 2.0, -0.1)
        with self.assertRaises(ValueError):
            heun.solve_ode_heun(f, 2.0, 1.0, 1.0, 0.1)
        with self.assertRaises(ValueError):
            heun.rk2_general_step(f, 0.0, 1.0, 0.1, a2=0.0)
        with self.assertRaises(ValueError):
            heun.exact_damped_oscillator(1.0, 1.0, 0.0, 0.0, 10.0, 1.0)
        with self.assertRaises(ValueError):
            heun.compute_error_metrics([1.0, 2.0], [1.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
