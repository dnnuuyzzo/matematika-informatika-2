import importlib
import math
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

nd = importlib.import_module("LIBRARY - (Numerical Differentiation) Math Library")


def run_tests() -> None:
    data = [0.0, 1.0, 4.0, 9.0]
    assert nd.diff_forward(data, dt=1.0) == [1.0, 3.0, 5.0]
    assert nd.diff_backward(data, dt=1.0) == [1.0, 3.0, 5.0]
    dc = nd.diff_central([1.0, 4.0, 9.0], dt=1.0)
    assert math.isclose(dc[1], 4.0, abs_tol=1e-9)
    d2 = nd.diff_second_central(data, dt=1.0)
    assert all(math.isclose(v, 2.0, abs_tol=1e-9) for v in d2)

    assert math.isclose(nd.hitung_mean([1, 2, 3, 4, 5]), 3.0, abs_tol=1e-9)
    assert math.isclose(nd.hitung_std([2, 4, 4, 4, 5, 5, 7, 9], sample=False), 2.0, abs_tol=1e-6)
    assert nd.hitung_median([3, 1, 2]) == 2.0
    assert nd.hitung_median([4, 1, 3, 2]) == 2.5
    assert math.isclose(nd.hitung_mad([1, 1, 2, 2, 4, 6, 9]), 1.0, abs_tol=1e-9)

    imp = nd.imputasi_mean([1.0, None, 3.0, float("nan"), 5.0])
    assert math.isclose(imp[1], 3.0) and math.isclose(imp[3], 3.0)
    mv = nd.moving_average([1.0, 2.0, 3.0, 4.0, 5.0], window=3)
    assert len(mv) == 5 and math.isclose(mv[2], 3.0)
    print("[PASS] Seluruh pengujian Numerical Differentiation Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
