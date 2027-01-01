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


def build_default_receivers():
    return [sa.ReceiverPoint(x=x, y=y, required_rssi_dbm=-70) for y in (5, 15, 25) for x in (5, 15, 25)]


def main() -> None:
    print("SIMULASI PENEMPATAN ACCESS POINT WI-FI (SIMULATED ANNEALING)")
    receivers = build_default_receivers()
    cfg = sa.SAConfig(initial_temp=100.0, final_temp=1.0, alpha=0.95, max_iter_per_temp=200, step_size=5.0)
    best_pos, best_cost, history = sa.simulated_annealing(
        (10.0, 10.0),
        lambda pos: sa.cost_function(sa.AccessPoint(pos[0], pos[1], 20.0), receivers),
        config=cfg,
        seed=42,
    )
    print(f"Posisi AP 1 optimal: ({best_pos[0]:.2f}, {best_pos[1]:.2f}) | Cost={best_cost:.4f} | Coverage={(1-best_cost)*100:.1f}%")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(history, color="#1f77b4", linewidth=1.6)
    ax.set_title("Kurva Konvergensi Simulated Annealing (AP 1)", fontweight="bold")
    ax.set_xlabel("Iterasi")
    ax.set_ylabel("Cost (1 - Coverage)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Simulated Annealing) Simulasi Konvergensi AP1.png", dpi=150)
    plt.close(fig)

    for alpha in [0.85, 0.95, 0.99]:
        c_alpha = sa.SAConfig(initial_temp=100.0, final_temp=1.0, alpha=alpha, max_iter_per_temp=150)
        _, bc, _ = sa.simulated_annealing((30.0, 30.0), lambda p: sa.cost_function(sa.AccessPoint(p[0], p[1]), receivers), c_alpha, seed=42)
        print(f"  alpha={alpha:.2f} -> best_cost={bc:.4f}")

    temps, t = [], 100.0
    while t > 1.0:
        temps.extend([t] * 200)
        t *= 0.95
    fig2, ax2 = plt.subplots(figsize=(8, 4.8))
    ax2.plot(temps, color="#d62728", linewidth=1.8)
    ax2.set_title("Jadwal Pendinginan Geometris (alpha = 0.95)", fontweight="bold")
    ax2.set_xlabel("Iterasi")
    ax2.set_ylabel("Temperatur (T)")
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Simulated Annealing) Jadwal Pendinginan Temperatur.png", dpi=150)
    plt.close(fig2)

    final_aps = [sa.AccessPoint(best_pos[0], best_pos[1], 20.0), sa.AccessPoint(30.0, 30.0, 20.0)]
    print(f"Skor Multi-AP Coverage: {sa.multi_ap_coverage(final_aps, receivers) * 100:.1f}%")
    sa.render_coverage_map(
        final_aps, receivers,
        str(VIS_DIR / "VISUALISASI - (Simulated Annealing) Peta Coverage Multi AP.png"),
        title="Peta Coverage Wi-Fi Multi-AP (Hasil Simulated Annealing)",
    )
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
