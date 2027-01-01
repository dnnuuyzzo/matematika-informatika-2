import importlib
import math
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

mc = importlib.import_module("LIBRARY - (Monte Carlo Integration) Math Library")


def run_tests() -> None:
    seq = mc.lcm_generate(5, 25, 15, 96, 1)
    assert seq == [40, 55, 46, 13, 52]
    assert math.isclose(mc.lcm_normalize(seq, 96)[0], 40 / 96)
    assert mc.is_full_period(5, 3, 16)

    table = mc.build_empirical_table([10, 20, 30], round_dp=2)
    assert math.isclose(table[0]["DP"], 10 / 60, abs_tol=1e-2)
    assert mc.inverse_transform_sample(table, 0.4) == 20

    metrics = mc.compute_metrics([100, 200, 300], [110, 190, 310])
    assert metrics["Total_Pred"] == 610 and metrics["Total_Real"] == 600 and "Akurasi_%" in metrics

    ks_res = mc.ks_test_result([680.0, 725.0, 681.0, 590.0, 751.0, 725.0, 630.0, 721.0, 730.0, 746.0, 561.0, 666.0])
    assert "ks_statistic" in ks_res and ks_res["ks_statistic"] > 0

    est, se = mc.monte_carlo_integrate_1d(lambda x: x * x, 0.0, 1.0, n_samples=20000, seed=7)
    assert abs(est - 1.0 / 3.0) < 3.0 * se + 0.01
    assert abs(mc.estimate_pi(10000, seed=7) - math.pi) < 0.06
    print("[PASS] Seluruh pengujian Monte Carlo Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
