import importlib
import math
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

nr = importlib.import_module("LIBRARY - (Newton-Raphson Method) Math Library")


def run_tests() -> None:
    root, hist = nr.newton_raphson_root_1d(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5)
    assert math.isclose(root, math.sqrt(2.0), abs_tol=1e-8)
    assert len(hist) >= 1

    g, h = nr.turunan_numerik_1d(lambda x: x ** 2, 3.0)
    assert math.isclose(g, 6.0, abs_tol=1e-3)
    assert math.isclose(h, 2.0, abs_tol=1e-3)

    x_opt, _, _ = nr.newton_raphson_opt(lambda x: -(x - 4.0) ** 2 + 10.0, 1.0, max_iter=40, tol=1e-6)
    assert math.isclose(x_opt, 4.0, abs_tol=1e-3)

    c = nr.prediksi_konsentrasi(80.0, 20.0, 4.0, 5.0)
    assert math.isclose(c, 4.0 * math.exp(-1.0), abs_tol=1e-9)

    r_monthly, _ = nr.annuity_interest_rate_nr(10_000_000.0, 900_000.0, 12, r0=0.01)
    check = 10_000_000.0 * r_monthly - 900_000.0 * (1.0 - (1.0 + r_monthly) ** (-12))
    assert abs(check) < 1e-4
    print("[PASS] Seluruh pengujian Newton-Raphson Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
