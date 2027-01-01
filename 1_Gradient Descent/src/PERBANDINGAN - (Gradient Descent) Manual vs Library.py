"""Perbandingan Implementasi: Regresi Linear Gradient Descent Mandiri vs Library Standar.

Membandingkan implementasi Regresi Linear berbasis Batch Gradient Descent dari
pustaka matematis mandiri (`lib/`) melawan metode analitik Ordinary Least Squares
(`scikit-learn` LinearRegression), `SGDRegressor`, dan metode kuasi-Newton BFGS
(`scipy.optimize.minimize`) pada dataset historis harga emas.

RUMUS MATEMATIS:
- Solusi Analitik OLS (Normal Equation):
    w* = sum((x_i - x_bar)(y_i - y_bar)) / sum((x_i - x_bar)^2),   b* = y_bar - w* x_bar
- Batch Gradient Descent (Mandiri):
    w_{t+1} = w_t - alpha * (2/n) * sum((w_t x_i + b_t - y_i) * x_i)
- Konversi Parameter Ternormalisasi ke Skala Rupiah/Hari:
    slope_IDR = w_norm * (sigma_y / sigma_x)
    intercept_IDR = y_bar - slope_IDR * x_bar + b_norm * sigma_y
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression, SGDRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "DATASET - (Gradient Descent) Harga Emas Historis.csv"
LIB_DIR = BASE_DIR / "lib"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

gd = importlib.import_module("LIBRARY - (Gradient Descent) Math Library")


def run_benchmark() -> pd.DataFrame:
    """Menjalankan perbandingan akurasi, parameter, dan waktu eksekusi antar metode."""
    df = pd.read_csv(DATA_PATH).sort_values("Hari_ke").reset_index(drop=True)
    x_raw = df["Hari_ke"].astype(float).tolist()
    y_raw = df["Harga_Rp_per_Gram"].astype(float).tolist()

    mx, sx = gd.zscore_fit(x_raw)
    my, sy = gd.zscore_fit(y_raw)
    x_norm = gd.zscore_transform(x_raw, mx, sx)
    y_norm = gd.zscore_transform(y_raw, my, sy)

    x_np = np.asarray(x_norm, dtype=float).reshape(-1, 1)
    y_np = np.asarray(y_norm, dtype=float)

    rows: List[Dict[str, object]] = []

    # 1. Implementasi Mandiri (Batch Gradient Descent)
    t0 = time.perf_counter()
    w_man, b_man, _ = gd.train_linear_regression_gd(x_norm, y_norm, learning_rate=0.05, epochs=1000)
    dt_man = (time.perf_counter() - t0) * 1000.0
    pred_man = gd.zscore_inverse(gd.predict_linear_1d(x_norm, w_man, b_man), my, sy)

    # 2. Scikit-Learn LinearRegression (Solusi Analitik / SVD)
    t0 = time.perf_counter()
    ols = LinearRegression().fit(x_np, y_np)
    dt_ols = (time.perf_counter() - t0) * 1000.0
    w_ols = float(ols.coef_[0])
    b_ols = float(ols.intercept_)
    pred_ols = gd.zscore_inverse(ols.predict(x_np).tolist(), my, sy)

    # 3. Scikit-Learn SGDRegressor (Stochastic Gradient Descent)
    t0 = time.perf_counter()
    sgd = SGDRegressor(loss="squared_error", penalty=None, learning_rate="invscaling", eta0=0.05, power_t=0.25, max_iter=2000, tol=1e-9, random_state=42)
    sgd.fit(x_np, y_np)
    dt_sgd = (time.perf_counter() - t0) * 1000.0
    w_sgd = float(sgd.coef_[0])
    b_sgd = float(sgd.intercept_[0])
    pred_sgd = gd.zscore_inverse(sgd.predict(x_np).tolist(), my, sy)

    # 4. SciPy BFGS
    t0 = time.perf_counter()
    opt_res = minimize(
        lambda th: np.mean((th[0] * x_np[:, 0] + th[1] - y_np) ** 2),
        x0=np.array([0.0, 0.0]),
        method="BFGS",
    )
    dt_bfgs = (time.perf_counter() - t0) * 1000.0
    w_bfgs, b_bfgs = float(opt_res.x[0]), float(opt_res.x[1])
    pred_bfgs = gd.zscore_inverse((w_bfgs * x_np[:, 0] + b_bfgs).tolist(), my, sy)

    entries = [
        ("GD Mandiri (lib)", w_man, b_man, pred_man, dt_man),
        ("Sklearn OLS (Exact)", w_ols, b_ols, pred_ols, dt_ols),
        ("Sklearn SGDRegressor", w_sgd, b_sgd, pred_sgd, dt_sgd),
        ("SciPy BFGS", w_bfgs, b_bfgs, pred_bfgs, dt_bfgs),
    ]

    print("=== PERBANDINGAN IMPLEMENTASI MANDIRI VS LIBRARY PYTHON ===")
    print(f"{'Metode':<22} | {'w_norm':>10} | {'Slope (Rp/hari)':>15} | {'MSE (Rp^2)':>15} | {'R^2':>8} | {'Waktu (ms)':>10}")
    print("-" * 92)
    for name, w_val, b_val, preds, dt_ms in entries:
        mse_val = gd.mean_squared_error(y_raw, preds)
        rmse_val = gd.root_mean_squared_error(y_raw, preds)
        r2_val = gd.r2_score_manual(y_raw, preds)
        slope_idr = w_val * (sy / sx)
        rows.append(
            {
                "Metode": name,
                "w_norm": w_val,
                "b_norm": b_val,
                "Slope_Rp_per_Hari": slope_idr,
                "MSE_Rp2": mse_val,
                "RMSE_Rp": rmse_val,
                "R2": r2_val,
                "Waktu_ms": dt_ms,
                "Selisih_w_vs_OLS": abs(w_val - w_ols),
            }
        )
        print(f"{name:<22} | {w_val:10.6f} | {slope_idr:15.2f} | {mse_val:15,.2f} | {r2_val:8.6f} | {dt_ms:10.3f}")

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(OUT_DIR / "LAPORAN - (Gradient Descent) Perbandingan Manual vs Library.csv", index=False)

    # Plot 1: Perbandingan garis regresi semua metode
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.scatter(x_raw, y_raw, color="#718096", s=26, alpha=0.65, label="Data Historis Emas")
    styles = [("-", "#d62728", 2.8), ("--", "#1f77b4", 2.0), (":", "#2ca02c", 2.2), ("-.", "#9467bd", 1.8)]
    for (name, _, _, preds, _), (ls, col, lw) in zip(entries, styles):
        ax.plot(x_raw, preds, linestyle=ls, color=col, linewidth=lw, label=name)
    ax.set_title("Perbandingan Garis Regresi Linear: GD Mandiri vs Library Standar", fontweight="bold")
    ax.set_xlabel("Indeks Waktu (Hari ke-n)")
    ax.set_ylabel("Harga Emas (Rp/gram)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Perbandingan Garis Regresi Metode.png", dpi=200)
    plt.close(fig)

    # Plot 2: Perbandingan selisih parameter terhadap solusi analitik OLS
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    non_ols = comp_df[comp_df["Metode"] != "Sklearn OLS (Exact)"]
    diffs = np.maximum(non_ols["Selisih_w_vs_OLS"].to_numpy(), 1e-16)
    bars = ax.bar(non_ols["Metode"], diffs, color=["#d62728", "#2ca02c", "#9467bd"], width=0.5)
    ax.set_yscale("log")
    ax.set_title("Selisih Bobot |w - w_OLS| terhadap Solusi Analitik Eksak", fontweight="bold")
    ax.set_ylabel("Galat Absolut Parameter (Skala Log)")
    ax.grid(True, axis="y", which="both", linestyle=":", alpha=0.6)
    for bar, val in zip(bars, diffs):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val * 1.3, f"{val:.2e}", ha="center", va="bottom", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Perbandingan Akurasi Parameter.png", dpi=200)
    plt.close(fig)

    return comp_df


def main() -> None:
    """Titik masuk utama skrip perbandingan."""
    run_benchmark()
    print(f"\nLaporan perbandingan & grafik tersimpan di: {OUT_DIR} dan {VIS_DIR}")


if __name__ == "__main__":
    main()
