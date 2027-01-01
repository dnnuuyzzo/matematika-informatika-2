import importlib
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


def main() -> None:
    print("IMPLEMENTASI OPTIMASI PENEMPATAN ACCESS POINT WI-FI (SIMULATED ANNEALING)")
    receivers = [sa.ReceiverPoint(x=x, y=y, required_rssi_dbm=-70) for y in (5, 15, 25) for x in (5, 15, 25)]
    config = sa.SAConfig(initial_temp=100.0, final_temp=1.0, alpha=0.95, max_iter_per_temp=200, step_size=5.0)
    best_pos, best_cost, history = sa.simulated_annealing(
        (10.0, 10.0),
        lambda pos: sa.cost_function(sa.AccessPoint(pos[0], pos[1], 20.0), receivers),
        config=config,
        seed=42,
    )
    print(f"Posisi optimal: ({best_pos[0]:.2f}, {best_pos[1]:.2f}) | Cost terbaik: {best_cost:.4f}")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(history, color="#1f77b4", linewidth=1.6)
    ax.set_title("Konvergensi Optimasi Penempatan AP (T=100, alpha=0.95)", fontweight="bold")
    ax.set_xlabel("Iterasi")
    ax.set_ylabel("Cost")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Simulated Annealing) Konvergensi Optimasi AP.png", dpi=150)
    plt.close(fig)

    final_aps = [sa.AccessPoint(best_pos[0], best_pos[1], 20.0), sa.AccessPoint(30.0, 30.0, 20.0)]
    sa.render_coverage_map(
        final_aps, receivers,
        str(VIS_DIR / "VISUALISASI - (Simulated Annealing) Peta Coverage Optimal.png"),
        title="Peta Coverage Wi-Fi Optimal (Simulated Annealing)",
    )
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
