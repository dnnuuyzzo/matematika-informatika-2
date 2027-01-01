import importlib
import sys
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

ga = importlib.import_module("LIBRARY - (Genetic Algorithm) Math Library")

LIMIT_FITNESS = 9999.0
FILE_SIZE_MB = 164.0
PING_MATRIX: Dict[str, Dict[str, float]] = {
    "A": {"A": 9999, "B": 6, "C": 9999, "D": 9999, "E": 1},
    "B": {"A": 6, "B": 9999, "C": 2, "D": 2, "E": 9999},
    "C": {"A": 9999, "B": 2, "C": 9999, "D": 1, "E": 9999},
    "D": {"A": 9999, "B": 2, "C": 1, "D": 9999, "E": 1},
    "E": {"A": 1, "B": 9999, "C": 9999, "D": 1, "E": 9999},
}
EXISTING_FTP = {
    "B": {"rate_kbps": 6998.0, "time_s": 23.0},
    "C": {"rate_kbps": 10731.0, "time_s": 15.0},
    "D": {"rate_kbps": 10731.0, "time_s": 15.0},
    "E": {"rate_kbps": 10731.0, "time_s": 15.0},
}


def main() -> None:
    print("IMPLEMENTASI OPTIMALISASI JARINGAN SERAT OPTIK (GENETIC ALGORITHM)")
    results = []
    for target in ["B", "C", "D", "E"]:
        path, ping_ms, history = ga.evolve_shortest_path(
            PING_MATRIX, "A", target, pop_size=20, max_iter=100, crossover_rate=0.8, mutation_rate=0.1, limit=LIMIT_FITNESS, seed=42
        )
        rate, sec = ga.calculate_ftp_metrics(ping_ms, FILE_SIZE_MB)
        res = {"end": target, "path": "-".join(path), "ping_ms": ping_ms, "history": history, "rate_kbps": rate, "time_s": sec}
        results.append(res)
        print(f"  A -> {target} | Path={res['path']:<9} | Ping={ping_ms:.1f} ms | Rate={rate:8.2f} KBps | Time={sec:5.2f} s")

    targets = [r["end"] for r in results]
    x = np.arange(len(targets))
    w = 0.35

    fig1, ax1 = plt.subplots(figsize=(8, 4.8))
    ax1.bar(x - w / 2, [EXISTING_FTP[t]["time_s"] for t in targets], w, label="Eksisting", color="#7f8cfa")
    ax1.bar(x + w / 2, [r["time_s"] for r in results], w, label="Optimasi GA", color="#9c2754")
    ax1.set_title("Perbandingan Waktu Tempuh FTP dari Simpul A", fontweight="bold")
    ax1.set_xticks(x, targets)
    ax1.set_xlabel("Simpul Tujuan")
    ax1.set_ylabel("Waktu Tempuh (s)")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Genetic Algorithm) Perbandingan Waktu Tempuh FTP.png", dpi=150)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(8, 4.8))
    ax2.bar(x - w / 2, [EXISTING_FTP[t]["rate_kbps"] for t in targets], w, label="Eksisting", color="#7f8cfa")
    ax2.bar(x + w / 2, [r["rate_kbps"] for r in results], w, label="Optimasi GA", color="#9c2754")
    ax2.set_title("Perbandingan Data Rate FTP dari Simpul A", fontweight="bold")
    ax2.set_xticks(x, targets)
    ax2.set_xlabel("Simpul Tujuan")
    ax2.set_ylabel("Data Rate (KBps)")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Genetic Algorithm) Perbandingan Data Rate FTP.png", dpi=150)
    plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(8, 4.8))
    for r in results:
        ax3.plot(r["history"], linewidth=2, label=f"A -> {r['end']} ({r['ping_ms']:.0f} ms)")
    ax3.set_title("Konvergensi Pencarian Jalur Terpendek GA", fontweight="bold")
    ax3.set_xlabel("Iterasi")
    ax3.set_ylabel("Waktu Tempuh Terbaik (ms)")
    ax3.legend()
    ax3.grid(True, linestyle="--", alpha=0.5)
    fig3.tight_layout()
    fig3.savefig(VIS_DIR / "VISUALISASI - (Genetic Algorithm) Konvergensi Jalur Serat Optik.png", dpi=150)
    plt.close(fig3)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
