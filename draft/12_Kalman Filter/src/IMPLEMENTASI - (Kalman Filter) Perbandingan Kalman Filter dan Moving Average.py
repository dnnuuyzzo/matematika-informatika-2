import importlib
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

kf_lib = importlib.import_module("LIBRARY - (Kalman Filter) Math Library")


@dataclass
class DatasetConfig:
    name: str
    label: str
    q: float
    r: float
    ma_window: int
    n_samples: int = 200


def generate_dataset(config: DatasetConfig, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = np.arange(config.n_samples)
    if config.name == "suhu":
        truth = 26.0 - 0.01 * t + 0.5 * np.sin(2 * np.pi * t / 50)
        noise_std = 0.3
    elif config.name == "gaya":
        truth = np.piecewise(t, [t < 60, (t >= 60) & (t < 140), t >= 140],
                             [lambda x: 10.0, lambda x: 10.0 + 0.15 * (x - 60), lambda x: 22.0])
        noise_std = 0.8
    else:
        truth = 30.0 * np.exp(-t / 80) + 5.0 + 0.3 * np.sin(2 * np.pi * t / 30)
        noise_std = 0.5
    return t, truth, truth + rng.normal(0, noise_std, size=config.n_samples)


def run_case(cfg: DatasetConfig) -> None:
    t, truth, measured = generate_dataset(cfg)
    kf = kf_lib.KalmanFilter1D(q=cfg.q, r=cfg.r, x0=float(measured[0]), p0=1.0)
    kf_est = np.array(kf.batch_filter(measured.tolist()))
    ma_est = np.array(kf_lib.moving_average(measured.tolist(), cfg.ma_window))

    print(f"[{cfg.label}] Q={cfg.q}, R={cfg.r}, MA={cfg.ma_window} | "
          f"Raw RMSE={kf_lib.rmse(truth, measured):.4f} | KF RMSE={kf_lib.rmse(truth, kf_est):.4f} | MA RMSE={kf_lib.rmse(truth, ma_est):.4f}")

    fig1, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.plot(t, measured, ".", alpha=0.45, markersize=3.5, label="Pengukuran (Noisy)")
    ax1.plot(t, truth, "--", linewidth=1.6, label="Sinyal Aktual")
    ax1.plot(t, kf_est, linewidth=1.5, label="Kalman Filter")
    ax1.plot(t, ma_est, linewidth=1.3, label=f"Moving Average (w={cfg.ma_window})")
    ax1.set_title(f"Perbandingan Kalman Filter vs Moving Average ({cfg.label})", fontweight="bold")
    ax1.set_xlabel("Sampel k")
    ax1.set_ylabel("Nilai")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / f"VISUALISASI - (Kalman Filter) Perbandingan {cfg.label}.png", dpi=160)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(9, 4.5))
    ax2.plot(t, truth - kf_est, label="Error Kalman Filter", alpha=0.8)
    ax2.plot(t, truth - ma_est, label=f"Error Moving Avg (w={cfg.ma_window})", alpha=0.8)
    ax2.axhline(0, color="black", linewidth=0.7)
    ax2.set_title(f"Residu Galat Estimasi ({cfg.label})", fontweight="bold")
    ax2.set_xlabel("Sampel k")
    ax2.set_ylabel("Galat")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / f"VISUALISASI - (Kalman Filter) Residu {cfg.label}.png", dpi=160)
    plt.close(fig2)


def main() -> None:
    print("IMPLEMENTASI KALMAN FILTER 1D VS MOVING AVERAGE")
    for cfg in [
        DatasetConfig("suhu", "Suhu", q=1e-5, r=1e-3, ma_window=3),
        DatasetConfig("gaya", "Gaya", q=1e-4, r=5e-4, ma_window=5),
        DatasetConfig("level_air", "Level Air", q=2e-5, r=1e-3, ma_window=2),
    ]:
        run_case(cfg)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
