import importlib
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

mc = importlib.import_module("LIBRARY - (Monte Carlo Integration) Math Library")

MONTHS = ["April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember", "Januari", "Februari", "Maret"]
QUEUE_DATA = [680, 725, 681, 590, 751, 725, 630, 721, 730, 746, 561, 666]


def main() -> None:
    print("MODUL PEMBELAJARAN MONTE CARLO & INTEGRASI NUMERIK")
    pi_est = mc.estimate_pi(n_samples=3000, seed=42)
    integ, se = mc.monte_carlo_integrate_1d(lambda x: math.sin(x), 0.0, math.pi, n_samples=10000, seed=42)
    print(f"[Level 1] Estimasi Pi (N=3000): {pi_est:.5f} | Integral sin(x) [0, pi] = {integ:.5f} ± {se:.5f} (eksak=2.0)")

    table = mc.build_empirical_table(QUEUE_DATA, round_dp=3)
    print("\n[Level 2] Tabel Distribusi Empiris (DP & DK):")
    for m_name, row in zip(MONTHS, table):
        print(f"  {m_name:9s} | DR={row['value']:3d} | DP={row['DP']:.3f} | DK={row['DK']:.3f} | [{row['low']:.3f}, {row['high']:.3f}]")

    z_seq = mc.lcm_generate(len(QUEUE_DATA), 25, 15, 96, 1)
    u_seq = mc.lcm_normalize(z_seq, 96)
    print("\n[Level 3] LCM (a=25, c=15, m=96, Z0=1):", z_seq)

    d_stat, mean_val, std_val = mc.ks_statistic_scratch([float(x) for x in QUEUE_DATA])
    print(f"[Level 4] Uji Normalitas KS: Mean={mean_val:.2f}, Std={std_val:.2f}, D_max={d_stat:.4f}")

    hs_seq = [mc.inverse_transform_sample(table, u) for u in u_seq]
    metrics = mc.compute_metrics(QUEUE_DATA, hs_seq)
    print(f"[Level 5] Total DR={metrics['Total_Real']}, Total HS={metrics['Total_Pred']}, Akurasi={metrics['Akurasi_%']:.2f}%, RMSE={metrics['RMSE']:.2f}")

    # Level 6: Law of Large Numbers convergence
    sample_sizes = [1, 12, 100, 1000]
    mean_totals = []
    state = 12345
    for n_runs in sample_sizes:
        totals = []
        for _ in range(n_runs):
            sim_sum = 0
            for _ in range(len(QUEUE_DATA)):
                state = (1664525 * state + 1013904223) % (2**32)
                sim_sum += mc.inverse_transform_sample(table, state / (2**32))
            totals.append(sim_sum)
        mean_totals.append(sum(totals) / len(totals))

    dk_vals = [0.0] + [r["DK"] for r in table]
    x_idx = list(range(len(QUEUE_DATA) + 1))
    fig1, ax1 = plt.subplots(figsize=(7.5, 4.8))
    ax1.step(x_idx, dk_vals, where="post", linewidth=2, color="#1f77b4")
    ax1.set_title("CDF Empiris (Dasar Inverse Transform Sampling)", fontweight="bold")
    ax1.set_xlabel("Indeks Bulan (0=awal, 12=Maret)")
    ax1.set_ylabel("Distribusi Kumulatif (DK)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Monte Carlo Integration) Simulasi CDF Empiris.png", dpi=160)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(7.5, 4.8))
    ax2.plot([str(n) for n in sample_sizes], mean_totals, marker="o", linewidth=2, color="#d95f02", label="Mean Total HS")
    ax2.axhline(sum(QUEUE_DATA), color="#2ca02c", linestyle="--", linewidth=1.8, label=f"Total DR ({sum(QUEUE_DATA)})")
    ax2.set_title("Konvergensi Law of Large Numbers pada Total Simulasi", fontweight="bold")
    ax2.set_xlabel("Jumlah Simulasi (N)")
    ax2.set_ylabel("Total Antrian")
    ax2.legend()
    ax2.grid(True, linestyle=":", alpha=0.6)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Monte Carlo Integration) Simulasi Konvergensi LLN.png", dpi=160)
    plt.close(fig2)
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
