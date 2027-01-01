import importlib
import sys
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

ga = importlib.import_module("LIBRARY - (Genetic Algorithm) Math Library")

LIMIT_FITNESS = 9999.0
ADJ_MATRIX: Dict[str, Dict[str, float]] = {
    "A": {"A": 9999, "B": 6, "C": 9999, "D": 9999, "E": 1},
    "B": {"A": 6, "B": 9999, "C": 2, "D": 2, "E": 9999},
    "C": {"A": 9999, "B": 2, "C": 9999, "D": 1, "E": 9999},
    "D": {"A": 9999, "B": 2, "C": 1, "D": 9999, "E": 1},
    "E": {"A": 1, "B": 9999, "C": 9999, "D": 1, "E": 9999},
}


def main() -> None:
    print("SIMULASI OPTIMASI JALUR JARINGAN DENGAN GENETIC ALGORITHM")
    results = {}
    for target in ["B", "C", "D", "E"]:
        path, t_ms, hist = ga.evolve_shortest_path(ADJ_MATRIX, "A", target, pop_size=12, max_iter=25, limit=LIMIT_FITNESS, seed=42)
        results[target] = (path, t_ms, hist)
        print(f"  A -> {target}: {'-'.join(path)} | Waktu={t_ms:.1f} ms")

    targets = list(results.keys())
    fig1, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.bar(targets, [results[t][1] for t in targets], color="#3498db")
    ax1.set_title("Waktu Tempuh Optimal per Simpul Tujuan (Simulasi GA)", fontweight="bold")
    ax1.set_xlabel("Simpul Tujuan")
    ax1.set_ylabel("Waktu (ms)")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Genetic Algorithm) Simulasi Waktu Tempuh Optimal.png", dpi=150)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(7.5, 4.5))
    hist_b = results["B"][2]
    ax2.plot(range(1, len(hist_b) + 1), hist_b, marker="o", color="#e74c3c", linewidth=2)
    ax2.set_title("Kurva Konvergensi Jalur A ke B (Simulasi GA)", fontweight="bold")
    ax2.set_xlabel("Generasi")
    ax2.set_ylabel("Waktu Terbaik (ms)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Genetic Algorithm) Simulasi Konvergensi A ke B.png", dpi=150)
    plt.close(fig2)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
