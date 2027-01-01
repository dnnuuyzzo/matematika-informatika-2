import importlib
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Integral Numerik Metode Trapezoid) Math Library")


def run_tests():
    res_func = math_lib.TrapezoidIntegrator.integrate_function(lambda x: x ** 2, 0.0, 2.0, 1000)
    assert abs(res_func - 8.0 / 3.0) < 1e-4

    total, rincian = math_lib.TrapezoidIntegrator.integrate_intervals([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
    assert abs(total - 3.0) < 1e-9 and len(rincian) == 2

    total2, _ = math_lib.TrapezoidIntegrator.integrate_intervals([0.0, 0.5, 1.5, 2.0], [0.0, 0.25, 2.25, 4.0])
    assert abs(total2 - (0.0625 + 1.25 + 1.5625)) < 1e-9

    kum = math_lib.energi_kumulatif([1.0, 2.0, 3.0])
    assert kum == [0.0, 1.0, 3.0, 6.0]

    print("[PASS] Seluruh pengujian Integral Numerik Metode Trapezoid Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
