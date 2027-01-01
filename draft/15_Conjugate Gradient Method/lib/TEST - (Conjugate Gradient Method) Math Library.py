import importlib
import sys
from pathlib import Path

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

cg_lib = importlib.import_module("LIBRARY - (Conjugate Gradient Method) Math Library")


def run_tests() -> None:
    # 1. Nonlinear CG on quadratic bowl
    f_quad = lambda w: float(w[0] ** 2 + 5.0 * w[1] ** 2)
    g_quad = lambda w: np.array([2.0 * w[0], 10.0 * w[1]])
    w_opt, hist = cg_lib.ConjugateGradientOptimizer.minimize(f_quad, g_quad, np.array([3.0, 4.0]), method="polak_ribiere", epochs=50)
    assert hist[-1] < 1e-8 and np.linalg.norm(w_opt) < 1e-4

    # 2. Linear CG for SPD system Ax = b
    A = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    b = np.array([1.0, 2.0, 3.0])
    x_sol, res_hist = cg_lib.linear_conjugate_gradient(A, b)
    assert np.linalg.norm(A @ x_sol - b) < 1e-9
    assert len(res_hist) <= 4  # Exact within n=3 steps theoretically

    print("[PASS] Seluruh pengujian Conjugate Gradient Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
