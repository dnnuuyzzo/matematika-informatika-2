import importlib
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Eliminasi Gauss-Jordan) Math Library")


def run_tests():
    A = [[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]]
    b = [8.0, -11.0, -3.0]
    sol, _, _ = math_lib.selesaikan_spl(A, b)
    assert math_lib.cek_residu(A, b, sol) < 1e-10
    assert abs(sol[0] - 2.0) < 1e-9 and abs(sol[1] - 3.0) < 1e-9 and abs(sol[2] + 1.0) < 1e-9

    inv_a = math_lib.invers_matriks([[4.0, 7.0], [2.0, 6.0]])
    assert abs(inv_a[0][0] - 0.6) < 1e-9 and abs(inv_a[0][1] + 0.7) < 1e-9
    assert abs(inv_a[1][0] + 0.2) < 1e-9 and abs(inv_a[1][1] - 0.4) < 1e-9

    print("[PASS] Seluruh pengujian Eliminasi Gauss-Jordan Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
