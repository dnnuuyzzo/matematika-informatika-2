import importlib
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Eigenvalue dan Eigenvector) Math Library")


def run_tests():
    assert math_lib.perkalian_matriks([[1, 2], [3, 4]], [[2, 0], [1, 2]]) == [[4.0, 4.0], [10.0, 8.0]]

    ev_dom, vec_dom = math_lib.power_iteration([[2.0, 1.0], [1.0, 2.0]])
    assert abs(ev_dom - 3.0) < 1e-6
    assert abs(abs(vec_dom[0]) - abs(vec_dom[1])) < 1e-5

    evals, _ = math_lib.jacobi_eigen_simetris([[2.0, 1.0], [1.0, 2.0]])
    assert abs(evals[0] - 3.0) < 1e-7 and abs(evals[1] - 1.0) < 1e-7

    ahp_m = [[1.0, 3.0, 5.0], [1.0 / 3.0, 1.0, 2.0], [1.0 / 5.0, 0.5, 1.0]]
    bobot, _, _, cr = math_lib.hitung_bobot_ahp(ahp_m)
    assert abs(sum(bobot) - 1.0) < 1e-9 and cr < 0.1

    print("[PASS] Seluruh pengujian Eigenvalue dan Eigenvector Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
