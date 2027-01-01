import importlib
import math
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

kf_lib = importlib.import_module("LIBRARY - (Kalman Filter) Math Library")


def run_tests() -> None:
    meas = [1.0, 1.2, 0.9, 1.1, 1.0]
    kf = kf_lib.KalmanFilter1D(q=1e-4, r=1e-2, x0=1.0, p0=1.0)
    est, traces = kf.batch_filter_with_trace(meas)
    assert len(est) == len(meas) and len(traces) == len(meas)
    assert all(0.0 < t.gain < 1.0 for t in traces)
    assert traces[-1].p_est < traces[0].p_est

    ma = kf_lib.moving_average(meas, window=3)
    assert math.isclose(ma[2], (1.0 + 1.2 + 0.9) / 3.0, abs_tol=1e-9)
    assert math.isclose(kf_lib.rmse([1.0, 2.0], [1.0, 2.0]), 0.0)
    assert math.isclose(kf_lib.mae([1.0, 3.0], [2.0, 2.0]), 1.0)
    print("[PASS] Seluruh pengujian Kalman Filter Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
