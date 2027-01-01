import importlib
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Gauss-Seidel) Math Library")


def run_tests():
    A = [[4.0, -1.0, 1.0], [-1.0, 3.0, -1.0], [1.0, -1.0, 2.0]]
    b = [10.0, 15.0, 10.0]
    dom, _ = math_lib.cek_dominansi_diagonal(A)
    assert dom is False
    dom_ok, _ = math_lib.cek_dominansi_diagonal([[4.0, -1.0, 1.0], [-1.0, 3.0, -1.0], [1.0, -1.0, 3.0]])
    assert dom_ok is True

    sol_eksak = math_lib.selesaikan_spl_gauss(A, b)
    sol_gs, _, err_gs = math_lib.iterasi_gauss_seidel(A, b, tol=1e-7, max_iter=60)
    sol_j, _, err_j = math_lib.iterasi_jacobi(A, b, tol=1e-7, max_iter=80)

    assert math_lib.cek_residu(A, b, sol_eksak) < 1e-12
    assert math_lib.cek_residu(A, b, sol_gs) < 1e-5
    assert math_lib.cek_residu(A, b, sol_j) < 1e-5
    assert len(err_gs) < len(err_j)

    print("[PASS] Seluruh pengujian Gauss-Seidel Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
