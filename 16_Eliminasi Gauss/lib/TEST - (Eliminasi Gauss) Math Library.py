import importlib
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Eliminasi Gauss) Math Library")


def run_tests():
    A3 = [[1, 1, 1], [2, 3, 1], [1, 2, 3]]
    b3 = [6, 14, 14]
    sol3, _, _, _ = math_lib.selesaikan_spl(A3, b3)
    assert math_lib.cek_residu(A3, b3, sol3) < 1e-10

    sol_gj = math_lib.gauss_jordan(A3, b3)
    for a, b in zip(sol3, sol_gj):
        assert abs(a - b) < 1e-9

    det3 = math_lib.determinan(A3)
    assert abs(det3 - 3.0) < 1e-9

    A4 = [[1, 1, 1, 1], [2, 1, -1, 3], [3, 2, 2, -1], [1, 2, 1, 2]]
    b4 = [2, 1, 8, 3]
    sol4, _, _, _ = math_lib.selesaikan_spl(A4, b4)
    assert math_lib.cek_residu(A4, b4, sol4) < 1e-10

    A5 = [
        [1, 1, 1, 1, 1],
        [2, 1, -1, 2, -1],
        [1, 2, 1, -1, 2],
        [-1, 1, 2, 1, 1],
        [2, 3, -1, 1, 2],
    ]
    b5 = [5, 12, 0, 0, 11]
    sol5, _, _, _ = math_lib.selesaikan_spl(A5, b5)
    assert math_lib.cek_residu(A5, b5, sol5) < 1e-10

    print("[PASS] Seluruh pengujian Eliminasi Gauss Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
