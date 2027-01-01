"""Pengujian Unit Pustaka Matematis Mandiri: Metode Euler dan Gerak Pegas.

Memverifikasi kebenaran implementasi Metode Euler Eksplisit, Symplectic, dan
Implisit pada simulasi gerak pegas, pertumbuhan eksponensial 1D, orde
konvergensi empiris O(h), konservasi energi, serta validasi input.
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

euler = importlib.import_module("LIBRARY - (Euler Method) Math Library")


class TestEulerMathLibrary(unittest.TestCase):
    """Kumpulan pengujian otomatis untuk pustaka matematis Metode Euler."""

    def test_spring_euler_accuracy_small_step(self) -> None:
        """Menguji akurasi Euler Eksplisit pada gerak pegas dengan langkah h = 0.001 dan h = 0.0001."""
        res_001 = euler.solve_spring_euler(k=10.0, m=0.1, x0=0.2, v0=0.0, t0=0.0, t_max=2.0 * math.pi, h=0.001)
        x_exact_001, _ = euler.spring_exact_solution(res_001["t"], k=10.0, m=0.1, x0=0.2, v0=0.0)
        m_001 = euler.compute_error_metrics(x_exact_001, res_001["x"])
        self.assertLess(m_001["rmse"], 0.035)

        res_0001 = euler.solve_spring_euler(k=10.0, m=0.1, x0=0.2, v0=0.0, t0=0.0, t_max=2.0 * math.pi, h=0.0001)
        x_exact_0001, _ = euler.spring_exact_solution(res_0001["t"], k=10.0, m=0.1, x0=0.2, v0=0.0)
        m_0001 = euler.compute_error_metrics(x_exact_0001, res_0001["x"])
        self.assertLess(m_0001["rmse"], 0.004)
        self.assertLess(m_0001["rmse"], m_001["rmse"] / 8.0)

    def test_spring_euler_instability_large_step(self) -> None:
        """Membuktikan amplitudo Euler Eksplisit tumbuh tak stabil pada h = 0.1 (omega*h = 1)."""
        res = euler.solve_spring_euler(k=10.0, m=0.1, x0=0.2, v0=0.0, t0=0.0, t_max=2.0 * math.pi, h=0.1)
        max_amp = max(abs(x) for x in res["x"])
        self.assertGreater(max_amp, 100.0)

    def test_symplectic_energy_conservation(self) -> None:
        """Memastikan Euler Semi-Implisit menjaga energi jauh lebih stabil dibanding Eksplisit."""
        exp_res = euler.solve_spring_euler(k=10.0, m=0.1, x0=0.2, v0=0.0, t0=0.0, t_max=2.0 * math.pi, h=0.01)
        sym_res = euler.solve_spring_symplectic(k=10.0, m=0.1, x0=0.2, v0=0.0, t0=0.0, t_max=2.0 * math.pi, h=0.01)

        e0 = 0.5 * 10.0 * (0.2 ** 2)
        e_exp = euler.spring_mechanical_energy(exp_res["x"], exp_res["v"], k=10.0, m=0.1)
        e_sym = euler.spring_mechanical_energy(sym_res["x"], sym_res["v"], k=10.0, m=0.1)

        self.assertGreater(e_exp[-1], e0 * 1.5)
        self.assertLess(abs(e_sym[-1] - e0) / e0, 0.05)

    def test_convergence_order_first_order(self) -> None:
        """Memverifikasi orde konvergensi empiris Metode Euler mendekati p = 1.0."""
        hs = [0.004, 0.002, 0.001, 0.0005]
        rmses = []
        for h in hs:
            res = euler.solve_spring_euler(k=10.0, m=0.1, x0=0.2, v0=0.0, t0=0.0, t_max=1.0, h=h)
            x_exact, _ = euler.spring_exact_solution(res["t"], k=10.0, m=0.1, x0=0.2, v0=0.0)
            rmses.append(euler.compute_error_metrics(x_exact, res["x"])["rmse"])
        order = euler.estimate_convergence_order(hs, rmses)
        self.assertGreater(order, 0.95)
        self.assertLess(order, 1.08)

    def test_scalar_exponential_and_backward_stiff(self) -> None:
        """Menguji PDB pertumbuhan eksponensial 1D dan kestabilan Backward Euler pada PDB stiff."""
        ts, ps = euler.solve_ode_euler(lambda t, p: 0.2 * p, 0.0, 100.0, 5.0, 0.01, method="explicit")
        exact_end = 100.0 * math.exp(0.2 * ts[-1])
        self.assertLess(abs(ps[-1] - exact_end) / exact_end, 0.01)

        _, ys_bck = euler.solve_ode_euler(lambda t, y: -15.0 * y, 0.0, 1.0, 2.0, 0.15, method="backward")
        self.assertGreater(ys_bck[-1], 0.0)
        self.assertLess(ys_bck[-1], 0.01)

    def test_validation_errors(self) -> None:
        """Memastikan parameter tidak valid menghasilkan ValueError."""
        with self.assertRaises(ValueError):
            euler.solve_spring_euler(k=-10.0)
        with self.assertRaises(ValueError):
            euler.solve_spring_euler(h=0.0)
        with self.assertRaises(ValueError):
            euler.solve_ode_euler(lambda t, y: y, 0.0, 1.0, 1.0, 0.1, method="unknown")


if __name__ == "__main__":
    unittest.main(verbosity=2)
