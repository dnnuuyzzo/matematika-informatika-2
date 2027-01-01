import importlib
import math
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

kf_lib = importlib.import_module("LIBRARY - (Kalman Filter) Math Library")


def generate_synthetic(n: int = 200, seed: int = 42):
    rng = random.Random(seed)
    truth, measured = [], []
    for i in range(n):
        if i < 60:
            val = 26.0 - 0.01 * i
        elif i < 120:
            val = 22.0 * math.exp(-(i - 60) / 25.0) + 10.0
        else:
            val = 10.0 + 0.5 * math.sin((i - 120) / 15.0)
        truth.append(val)
        measured.append(val + rng.gauss(0.0, 0.45))
    return truth, measured


def main() -> None:
    print("SIMULASI STEP-BY-STEP KALMAN FILTER 1D")
    sample = [1.0, 1.2, 0.9, 1.1, 1.0, 1.3, 0.8]
    print("Moving Average (w=3):", [round(v, 3) for v in kf_lib.moving_average(sample, 3)])

    _, traces = kf_lib.KalmanFilter1D(q=1e-5, r=0.01, x0=-0.39, p0=0.1).batch_filter_with_trace([-0.39, -0.49, -0.48])
    for t in traces:
        print(f"k={t.k} | z={t.z:+.4f} | x_pred={t.x_pred:+.4f} | K={t.gain:.4f} | x_est={t.x_est:+.4f} | P_est={t.p_est:.5f}")

    truth, measured = generate_synthetic()
    ma3 = kf_lib.moving_average(measured, 3)
    print(f"\nRMSE Raw={kf_lib.rmse(truth, measured):.4f} | MA(3)={kf_lib.rmse(truth, ma3):.4f}")

    scenarios = [
        ("Standar (Q=1e-5, R=1e-3)", 1e-5, 1e-3),
        ("Halus / R Besar (Q=1e-5, R=0.5)", 1e-5, 0.5),
        ("Responsif / Q Besar (Q=0.05, R=0.1)", 0.05, 0.1),
    ]
    fig1, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.plot(measured, ".", alpha=0.4, markersize=3, label="Pengukuran (Noisy)")
    ax1.plot(truth, "--", linewidth=1.5, label="Sinyal Aktual")
    ax1.plot(ma3, linewidth=1.2, label="Moving Avg (3)")
    for label, q, r in scenarios:
        est = kf_lib.KalmanFilter1D(q=q, r=r, x0=measured[0], p0=1.0).batch_filter(measured)
        print(f"RMSE {label}: {kf_lib.rmse(truth, est):.4f}")
        ax1.plot(est, linewidth=1.5, label=label)
    ax1.set_title("Simulasi Kalman Filter 1D vs Moving Average", fontweight="bold")
    ax1.set_xlabel("Sampel k")
    ax1.set_ylabel("Nilai")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Kalman Filter) Simulasi Sensitivitas Q dan R.png", dpi=160)
    plt.close(fig1)

    step_truth = [10.0] * 20 + [25.0] * 20
    rng = random.Random(7)
    step_meas = [v + rng.gauss(0, 0.5) for v in step_truth]
    kf_low = kf_lib.KalmanFilter1D(q=1e-5, r=0.25, x0=10.0, p0=1.0).batch_filter(step_meas)
    kf_high = kf_lib.KalmanFilter1D(q=0.5, r=0.25, x0=10.0, p0=1.0).batch_filter(step_meas)

    fig2, ax2 = plt.subplots(figsize=(9, 4.8))
    ax2.plot(step_truth, "--", linewidth=1.6, label="Sinyal Step Aktual")
    ax2.plot(step_meas, ".", alpha=0.55, markersize=4, label="Pengukuran")
    ax2.plot(kf_low, linewidth=1.6, label="Kalman Q=1e-5 (Lag)")
    ax2.plot(kf_high, linewidth=1.6, label="Kalman Q=0.5 (Responsif)")
    ax2.set_title("Respon Lonjakan Mendadak: Lag vs Responsivitas", fontweight="bold")
    ax2.set_xlabel("Sampel k")
    ax2.set_ylabel("Nilai")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Kalman Filter) Simulasi Lonjakan Mendadak.png", dpi=160)
    plt.close(fig2)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
