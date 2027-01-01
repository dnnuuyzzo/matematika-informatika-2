import importlib
import math
import sys
from pathlib import Path

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

svd_lib = importlib.import_module("LIBRARY - (Singular Value Decomposition) Math Library")


def run_tests() -> None:
    A = [[3.0, 1.0, 1.0], [-1.0, 3.0, 1.0]]
    U, Sigma, VT = svd_lib.svd_2x3(A)
    assert len(U) == 2 and len(Sigma) == 2 and len(VT) == 3
    assert math.isclose(Sigma[0][0], math.sqrt(12.0), abs_tol=1e-6)
    assert math.isclose(Sigma[1][1], math.sqrt(10.0), abs_tol=1e-6)

    Ug, sg, VTg = svd_lib.svd_manual_general([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    A_rec = svd_lib.reconstruct_svd(Ug, sg, VTg)
    err = svd_lib.frobenius_norm([[a - b for a, b in zip(r1, r2)] for r1, r2 in zip([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], A_rec)])
    assert err < 1e-6

    Ac = np.array([[1j, 0, -1], [1, 1, -1j], [2, 0, 5j], [0, 2j, 2]], dtype=complex)
    assert svd_lib.verify_svd_properties(Ac)["passed"]
    bc = np.array([3, 4j, -3j, -5], dtype=complex)
    x_opt = svd_lib.least_squares_solution(Ac, bc)
    assert np.linalg.norm(Ac.conj().T @ (Ac @ x_opt - bc)) < 1e-10

    img = np.random.default_rng(42).random((64, 64)) * 255.0
    comp, info = svd_lib.compress_image_svd(img, k=16)
    assert comp.shape == (64, 64) and info["compression_ratio"] < 1.0
    print("[PASS] Seluruh pengujian SVD Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
