import importlib
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

rk = importlib.import_module("LIBRARY - (Runge-Kutta Method) Math Library")


def run_tests() -> None:
    probs = rk.get_benchmark_problems()
    poly, decay = probs[0], probs[1]

    res_rk3_poly = rk.solve_ode(poly.f, poly.x0, poly.y0, poly.x_end, 0.5, rk.rk3_classical_step, "RK3")
    m_poly = rk.compute_metrics(res_rk3_poly, poly)
    assert m_poly["rmse"] < 1e-12, f"RK3 harus eksak pada polinomial kubik, RMSE={m_poly['rmse']}"

    hs = [0.2, 0.1, 0.05, 0.025]
    for name, fn, expected_order in [
        ("RK2_Heun", rk.rk2_heun_step, 2.0),
        ("RK3_Ralston", rk.rk3_ralston_step, 3.0),
        ("RK4_Classical", rk.rk4_classical_step, 4.0),
    ]:
        errs = [
            rk.compute_metrics(rk.solve_ode(decay.f, decay.x0, decay.y0, decay.x_end, h, fn, name), decay)["rmse"]
            for h in hs
        ]
        order = rk.estimate_convergence_order(hs, errs)
        assert expected_order - 0.25 < order < expected_order + 0.25, f"{name} order={order}"

    print("[PASS] Seluruh pengujian Runge-Kutta Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
