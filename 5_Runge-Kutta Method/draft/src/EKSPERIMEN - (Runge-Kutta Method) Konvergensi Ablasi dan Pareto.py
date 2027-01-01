import importlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

rk = importlib.import_module("LIBRARY - (Runge-Kutta Method) Math Library")


def exp1_step_size_convergence() -> dict:
    probs = [p for p in rk.get_benchmark_problems() if p.exact is not None]
    hs = [0.5, 0.25, 0.125, 0.0625, 0.03125]
    methods = {
        "Euler": rk.euler_step,
        "RK2_Heun": rk.rk2_heun_step,
        "RK3_Classical": rk.rk3_classical_step,
        "RK4_Classical": rk.rk4_classical_step,
    }
    summary = {}
    plot_names = {
        "Poly3_Standard": "Konvergensi Poly3 Standard.png",
        "Decay_Exp": "Konvergensi Decay Exp.png",
        "Oscillatory_Trig": "Konvergensi Oscillatory Trig.png",
    }

    for prob in probs:
        summary[prob.name] = {}
        fig, ax = plt.subplots(figsize=(8, 5))
        for mname, sfn in methods.items():
            errs = [
                rk.compute_metrics(rk.solve_ode(prob.f, prob.x0, prob.y0, prob.x_end, h, sfn, mname), prob)["rmse"]
                for h in hs
            ]
            order = rk.estimate_convergence_order(hs, errs)
            summary[prob.name][mname] = {"hs": hs, "rmse": errs, "empirical_order": order}
            ax.loglog(hs, errs, marker="o", linewidth=2, label=f"{mname} (p≈{order:.2f})")

        ax.set_title(f"Konvergensi Metode Numerik Orde 1-4 ({prob.name})", fontweight="bold")
        ax.set_xlabel("Ukuran Langkah h (skala log)")
        ax.set_ylabel("RMSE (skala log)")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(VIS_DIR / f"VISUALISASI - (Runge-Kutta Method) {plot_names[prob.name]}", dpi=160)
        plt.close(fig)
    return summary


def exp2_ablation_rk3_weights() -> dict:
    prob = rk.get_benchmark_problems()[3]
    h = 0.05
    weight_configs = {
        "Classical (1/6, 4/6, 1/6)": (1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0),
        "Midpoint Heavy (0, 1, 0)": (0.0, 1.0, 0.0),
        "Endpoint Avg (0.5, 0, 0.5)": (0.5, 0.0, 0.5),
        "Uniform (1/3, 1/3, 1/3)": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    }
    results = {}
    for label, w in weight_configs.items():
        res = rk.solve_ode(
            prob.f, prob.x0, prob.y0, prob.x_end, h,
            lambda f, x, y, step, weights=w: rk.rk3_classical_step(f, x, y, step, weights=weights),
            name=label,
        )
        results[label] = rk.compute_metrics(res, prob)

    labels = list(results.keys())
    rmses = [results[k]["rmse"] for k in labels]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(labels, rmses, color=["#2b6cb0", "#718096", "#dd6b20", "#38a169"])
    ax.set_xscale("log")
    ax.set_xlabel("RMSE (skala log) pada Oscillatory_Trig, h=0.05")
    ax.set_title("Ablasi Bobot Kombinasi Tahap Runge-Kutta Orde 3", fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Runge-Kutta Method) Ablasi Bobot Kombinasi Tahap RK3.png", dpi=160)
    plt.close(fig)
    return results


def exp3_pareto_efficiency() -> dict:
    prob_nl = rk.get_benchmark_problems()[2]
    ref = rk.solve_ode(prob_nl.f, prob_nl.x0, prob_nl.y0, prob_nl.x_end, 0.005, rk.rk4_classical_step, "ref")
    hs = [0.4, 0.2, 0.1, 0.05]
    configs = [
        ("Euler", rk.euler_step),
        ("RK2_Heun", rk.rk2_heun_step),
        ("RK3_Classical", rk.rk3_classical_step),
        ("RK3_Ralston", rk.rk3_ralston_step),
        ("RK4_Classical", rk.rk4_classical_step),
    ]
    out = {}
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for name, fn in configs:
        evals, rmses = [], []
        for h in hs:
            m = rk.compute_metrics(rk.solve_ode(prob_nl.f, prob_nl.x0, prob_nl.y0, prob_nl.x_end, h, fn, name), prob_nl, ref.xs, ref.ys)
            evals.append(m["func_evals"])
            rmses.append(m["rmse"])
        out[name] = {"func_evals": evals, "rmse": rmses}
        ax.loglog(evals, rmses, marker="s", linewidth=2, label=name)

    ax.set_xlabel("Total Evaluasi Fungsi (Biaya Komputasi)")
    ax.set_ylabel("RMSE vs Solusi Referensi RK4 (skala log)")
    ax.set_title("Efisiensi Pareto Metode Numerik pada Nonlinear Riccati", fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Runge-Kutta Method) Efisiensi Pareto Metode Numerik.png", dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    report = {
        "exp1_convergence": exp1_step_size_convergence(),
        "exp2_ablation_weights": exp2_ablation_rk3_weights(),
        "exp3_pareto_efficiency": exp3_pareto_efficiency(),
    }
    report_path = OUT_DIR / "LAPORAN - (Runge-Kutta Method) Hasil Eksperimen Konvergensi Ablasi Pareto.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Laporan tersimpan di: {report_path}")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
