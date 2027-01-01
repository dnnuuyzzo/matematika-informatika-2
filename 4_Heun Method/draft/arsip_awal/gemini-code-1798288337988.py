from pathlib import Path
from core.systems import OscillatorParams
from experiments.exp_hyperparams import run_step_size_experiment
from experiments.exp_algorithms import run_algorithm_comparison
from experiments.exp_regimes import run_regime_and_nonlinear_experiment
from experiments.exp_ablation import run_ablation_study
from viz.plots import plot_convergence, plot_algorithms, plot_regimes


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    base = OscillatorParams()

    conv_rows = run_step_size_experiment(base)
    plot_convergence(conv_rows, out_dir / "exp1_convergence.png")
    print("[Exp 1 - Hyperparameter h]")
    for r in conv_rows:
        print(f"  h={r['h']:5.3f} | RMSE={r['rmse']:.5f} | MaxErr={r['max_err']:.5f} | {r['runtime_ms']:.2f} ms")

    algo_res = run_algorithm_comparison(base)
    plot_algorithms(algo_res, out_dir / "exp2_algorithms.png")
    print("\n[Exp 2 - Perbandingan Solver]")
    for name, d in algo_res.items():
        m = d["metrics"]
        print(f"  {name:16s} | RMSE={m['rmse']:.6f} | MaskedMAPE={m['masked_mape_pct']:.2f}% | {d['runtime_ms']:.2f} ms")

    reg_res = run_regime_and_nonlinear_experiment()
    plot_regimes(reg_res, out_dir / "exp3_regimes.png")
    print("\n[Exp 3 - Variasi Rezim & Non-Linearitas]")
    for name, d in reg_res.items():
        print(f"  {name:18s} | RMSE={d['metrics']['rmse']:.5f} | MaxEnergyDrift={d['energy_drift']:.3f}")

    abl_rows = run_ablation_study(base)
    print("\n[Exp 4 - Ablation Study Korektor Heun]")
    for r in abl_rows:
        print(f"  {r['config']:22s} | RMSE={r['rmse']:.5f} | MaxErr={r['max_err']:.5f}")


if __name__ == "__main__":
    main()