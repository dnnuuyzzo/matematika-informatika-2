import importlib
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

sa = importlib.import_module("LIBRARY - (Simulated Annealing) Math Library")


def _cost(pos, receivers):
    return sa.cost_function(sa.AccessPoint(pos[0], pos[1], 20.0), receivers)


def run_ga(receivers, rng: random.Random):
    pop = [(rng.uniform(0, 40), rng.uniform(0, 40)) for _ in range(50)]
    history = []
    for _ in range(50):
        pop = [
            (
                max(0.0, min(40.0, (p1[0] + p2[0]) / 2.0 + rng.uniform(-2, 2))),
                max(0.0, min(40.0, (p1[1] + p2[1]) / 2.0 + rng.uniform(-2, 2))),
            )
            for p1, p2 in ((rng.choice(pop), rng.choice(pop)) for _ in range(50))
        ]
        best = min(pop, key=lambda p: _cost(p, receivers))
        history.append(_cost(best, receivers))
    return _cost(best, receivers), history


def run_hc(initial_pos, receivers, rng: random.Random):
    curr, curr_c = initial_pos, _cost(initial_pos, receivers)
    history = [curr_c]
    for _ in range(500):
        cand = (max(0.0, min(40.0, curr[0] + rng.uniform(-3, 3))), max(0.0, min(40.0, curr[1] + rng.uniform(-3, 3))))
        cand_c = _cost(cand, receivers)
        if cand_c < curr_c:
            curr, curr_c = cand, cand_c
        history.append(curr_c)
    return curr_c, history


def run_rs(receivers, rng: random.Random):
    best_c = _cost((10.0, 10.0), receivers)
    history = [best_c]
    for _ in range(500):
        best_c = min(best_c, _cost((rng.uniform(0, 40), rng.uniform(0, 40)), receivers))
        history.append(best_c)
    return best_c, history


def main() -> None:
    print("EKSPERIMEN PERBANDINGAN OPTIMIZER PENEMPATAN WI-FI AP")
    rng = random.Random(42)
    receivers = [sa.ReceiverPoint(x=x, y=y, required_rssi_dbm=-70) for y in (5, 15, 25) for x in (5, 15, 25)]
    cfg = sa.SAConfig(initial_temp=100.0, final_temp=1.0, alpha=0.95, max_iter_per_temp=200, step_size=5.0)

    _, sa_cost, sa_hist = sa.simulated_annealing((10.0, 10.0), lambda p: _cost(p, receivers), cfg, seed=42)
    ga_cost, ga_hist = run_ga(receivers, rng)
    hc_cost, hc_hist = run_hc((10.0, 10.0), receivers, rng)
    rs_cost, rs_hist = run_rs(receivers, rng)
    print(f"SA={sa_cost:.4f} | GA={ga_cost:.4f} | HC={hc_cost:.4f} | RS={rs_cost:.4f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sa_hist[:500], label="Simulated Annealing", color="#1f77b4", linewidth=1.8)
    ax.plot(ga_hist, label="Genetic Algorithm", color="#ff7f0e", linewidth=1.8)
    ax.plot(hc_hist, label="Hill Climbing", color="#2ca02c", linewidth=1.8)
    ax.plot(rs_hist, label="Random Search", color="#d62728", linewidth=1.8)
    ax.set_title("Perbandingan Konvergensi Algoritma Optimasi Wi-Fi AP", fontweight="bold")
    ax.set_xlabel("Iterasi / Generasi")
    ax.set_ylabel("Cost (1 - Coverage)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Simulated Annealing) Perbandingan Konvergensi Optimizer.png", dpi=150)
    plt.close(fig)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
