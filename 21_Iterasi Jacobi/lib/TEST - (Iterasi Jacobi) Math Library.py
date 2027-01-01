import importlib
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Iterasi Jacobi) Math Library")


def run_tests():
    A = [[4.0, 1.0], [1.0, 3.0]]
    b = [5.0, 5.0]
    assert math_lib.periksa_dominan_diagonal(A) is True

    sol_j, _, err_j = math_lib.iterasi_jacobi(A, b, tol=1e-8, max_iter=100)
    sol_gs, _, err_gs = math_lib.iterasi_gauss_seidel(A, b, tol=1e-8, max_iter=100)
    assert math_lib.cek_residu(A, b, sol_j) < 1e-6
    assert math_lib.cek_residu(A, b, sol_gs) < 1e-6
    assert len(err_gs) <= len(err_j)

    assert math_lib.periksa_dominan_diagonal([[1.0, 3.0], [3.0, 1.0]]) is False
    print("[PASS] Seluruh pengujian Iterasi Jacobi Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
