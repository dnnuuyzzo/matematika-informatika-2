import importlib
import math
import random
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

sa = importlib.import_module("LIBRARY - (Simulated Annealing) Math Library")


def run_tests() -> None:
    assert math.isclose(sa.euclidean_distance((0, 0), (3, 4)), 5.0, abs_tol=1e-9)
    assert math.isclose(sa.euclidean_distance_3d((0, 0, 0), (1, 2, 2)), 3.0, abs_tol=1e-9)

    r1 = sa.rssi(1.0, freq_mhz=2400.0, tx_power_dbm=20.0)
    r10 = sa.rssi(10.0, freq_mhz=2400.0, tx_power_dbm=20.0)
    assert r1 > r10

    receivers = [sa.ReceiverPoint(x=10, y=10, required_rssi_dbm=-70), sa.ReceiverPoint(x=20, y=20, required_rssi_dbm=-70)]
    cfg = sa.SAConfig(initial_temp=50.0, final_temp=1.0, alpha=0.9, max_iter_per_temp=40, bounds_x=(0, 30), bounds_y=(0, 30))
    best_pos, best_cost, hist = sa.simulated_annealing(
        (0.0, 0.0),
        lambda p: sa.cost_function(sa.AccessPoint(p[0], p[1]), receivers),
        config=cfg,
        seed=42,
    )
    assert best_cost <= 0.5 and len(hist) > 0
    assert sa.metropolis_accept(-1.0, 10.0, random.Random(1)) is True
    print(f"[PASS] Seluruh pengujian Simulated Annealing Math Library berhasil (best_pos={best_pos[0]:.2f},{best_pos[1]:.2f}).")


if __name__ == "__main__":
    run_tests()
