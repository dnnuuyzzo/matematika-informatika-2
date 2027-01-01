import importlib
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Integral Numerik Metode Riemann) Math Library")


def run_tests():
    f = lambda x: x ** 2
    eksak = 1.0 / 3.0

    hasil_tengah = math_lib.riemann_tengah(f, 0.0, 1.0, 200)
    assert math_lib.hitung_galat(eksak, hasil_tengah) < 1e-4

    hasil_trap = math_lib.trapesium_komposit(f, 0.0, 1.0, 100)
    assert math_lib.hitung_galat(eksak, hasil_trap) < 1e-4

    luas_dc, segs = math_lib.riemann_divide_and_conquer(f, 0.0, 1.0, 0.02)
    assert math_lib.hitung_galat(eksak, luas_dc) < 1e-3 and len(segs) > 10

    assert abs(math_lib.hitung_polinom([10, 4, -1, 1], 2.0) - 22.0) < 1e-12
    assert abs(math_lib.hitung_luas_trapesium_diskret([0.0, 1.0, 4.0], 1.0) - 3.0) < 1e-12

    print("[PASS] Seluruh pengujian Integral Numerik Metode Riemann Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
