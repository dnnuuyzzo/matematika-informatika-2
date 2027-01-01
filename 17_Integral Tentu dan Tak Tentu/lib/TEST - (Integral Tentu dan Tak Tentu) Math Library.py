import importlib
import math
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Integral Tentu dan Tak Tentu) Math Library")


def run_tests():
    # Antiturunan 3x^2 -> x^3 => integral [0, 2] = 8
    koef = [0.0, 0.0, 3.0]
    assert abs(math_lib.integral_tentu_polinomial(koef, 0.0, 2.0) - 8.0) < 1e-12

    # Integral x^2 di [0, 3] = 9
    assert abs(math_lib.integral_simpson(lambda x: x ** 2, 0.0, 3.0, 100) - 9.0) < 1e-10
    assert abs(math_lib.jumlah_riemann_kiri(lambda x: x ** 2, 0.0, 3.0, 1000) - 9.0) < 0.02
    assert abs(math_lib.jumlah_riemann_kanan(lambda x: x ** 2, 0.0, 3.0, 1000) - 9.0) < 0.02

    # Volume benda putar y = x^2 di [0, 2]
    v_cakram = math_lib.volume_cakram(lambda x: x ** 2, 0.0, 2.0, 1000)
    assert abs(v_cakram - (32.0 / 5.0) * math.pi) < 1e-8

    v_kulit = math_lib.volume_kulit_tabung(lambda x: x ** 2, 0.0, 2.0, 1000)
    assert abs(v_kulit - 8.0 * math.pi) < 1e-8

    print("[PASS] Seluruh pengujian Integral Tentu dan Tak Tentu Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
