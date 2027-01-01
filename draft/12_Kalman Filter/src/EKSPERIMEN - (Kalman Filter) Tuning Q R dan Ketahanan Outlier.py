import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

kf_lib = importlib.import_module("LIBRARY - (Kalman Filter) Math Library")


def make_datasets(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = 600
    t = np.arange(n, dtype=float)
    truth_sr = np.piecewise(t, [t < 150, (t >= 150) & (t < 350), t >= 350],
                            [lambda x: 25.0, lambda x: 25.0 + 0.02 * (x - 150), lambda x: 29.0 - 0.005 * (x - 350)])
    meas_sr = truth_sr + rng.normal(0.0, 0.35, size=n)

    truth_sp = 12.0 * np.exp(-t / 220.0) + 8.0
    spike_idx = np.array([70, 140, 260, 410, 515])
    meas_sp = truth_sp + rng.normal(0.0, 0.25, size=n)
    meas_sp[spike_idx] += np.array([6.0, -5.5, 7.2, -6.8, 5.0])

    return {
        "step_ramp": {"t": t, "truth": truth_sr, "measured": meas_sr},
        "outlier_spike": {"t": t, "truth": truth_sp, "measured": meas_sp, "spike_idx": spike_idx},
    }


def main() -> None:
    ds = make_datasets()
    sr = ds["step_ramp"]
    grid_rows = []
    for q in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
        for r in [1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
            est = kf_lib.KalmanFilter1D(q=q, r=r, x0=float(sr["measured"][0]), p0=1.0).batch_filter(sr["measured"].tolist())
            grid_rows.append({"q": q, "r": r, "rmse": kf_lib.rmse(sr["truth"].tolist(), est)})
    df_grid = pd.DataFrame(grid_rows).sort_values("rmse")
    print("[EKSPERIMEN 1] Top 3 Grid Search Q & R:\n", df_grid.head(3).to_string(index=False))

    best = df_grid.iloc[0]
    best_est = kf_lib.KalmanFilter1D(q=best["q"], r=best["r"], x0=float(sr["measured"][0]), p0=1.0).batch_filter(sr["measured"].tolist())
    fig1, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.plot(sr["t"], sr["measured"], ".", alpha=0.3, markersize=3, label="Pengukuran")
    ax1.plot(sr["t"], sr["truth"], "--", linewidth=1.6, label="Sinyal Aktual")
    ax1.plot(sr["t"], best_est, linewidth=1.5, label=f"Optimal KF (Q={best['q']}, R={best['r']})")
    ax1.set_title("Kalman Filter Optimal pada Sinyal Step-Ramp", fontweight="bold")
    ax1.set_xlabel("Sampel k")
    ax1.set_ylabel("Nilai")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Kalman Filter) Eksperimen Grid Search Optimal.png", dpi=160)
    plt.close(fig1)

    sp = ds["outlier_spike"]
    est_sp = kf_lib.KalmanFilter1D(q=1e-5, r=1e-3, x0=float(sp["measured"][0]), p0=1.0).batch_filter(sp["measured"].tolist())
    print("\n[EKSPERIMEN 2] Ablasi Outlier / Spike:")
    for idx in sp["spike_idx"]:
        print(f"  k={idx:3d} | True={sp['truth'][idx]:.2f} | Meas={sp['measured'][idx]:.2f} | KF={est_sp[idx]:.2f}")

    fig2, ax2 = plt.subplots(figsize=(9, 4.8))
    ax2.plot(sp["t"], sp["measured"], ".", alpha=0.4, markersize=3, label="Pengukuran + Spikes")
    ax2.plot(sp["t"], sp["truth"], "--", linewidth=1.6, label="Sinyal Aktual")
    ax2.plot(sp["t"], est_sp, linewidth=1.5, label="Kalman Filter")
    ax2.scatter(sp["spike_idx"], sp["measured"][sp["spike_idx"]], color="red", s=45, zorder=5, label="Outliers")
    ax2.set_title("Ketahanan Kalman Filter terhadap Outlier dan Spike", fontweight="bold")
    ax2.set_xlabel("Sampel k")
    ax2.set_ylabel("Nilai")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Kalman Filter) Eksperimen Ketahanan Outlier Spike.png", dpi=160)
    plt.close(fig2)
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
