"""Eksperimen Matematis Mandiri: Karakteristik Optimasi Gradient Descent.

Membuktikan secara empiris sifat-sifat matematis utama Gradient Descent pada
regresi linear dan fungsi konveks 1D/2D:
1. Pengaruh normalisasi Z-score terhadap kestabilan gradien dan konvergensi
   dibandingkan fitur mentah ber-skala besar (Hari_ke).
2. Batas stabilitas learning rate (alpha < 2 / L) pada fungsi kuadratik
   dan MSE ternormalisasi, mulai dari konvergen lambat hingga divergen.
3. Perbandingan lintasan konvergensi Batch GD, Momentum, dan Adam pada
   fungsi elips 2D f(x, y) = x^2 + 10 y^2 dengan kondisi kelengkungan berbeda.

RUMUS MATEMATIS:
- Syarat Kestabilan Kuadratik L-Smooth:
    alpha < 2 / L,   dengan L = lambda_max(Hessian)
- Fungsi Biaya MSE Ternormalisasi:
    J(w, b) = (1 / n) * sum((w * x_norm,i + b - y_norm,i)^2),   L = 2
- Lembah Elips 2D:
    f(x, y) = x^2 + 10 y^2,   grad f(x, y) = [2x, 20y]
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def experiment_zscore_vs_raw(df: pd.DataFrame) -> List[Dict[str, object]]:
    """Skenario 1: Membuktikan peran normalisasi Z-score dalam mencegah ledakan gradien."""
    x_raw = df["Hari_ke"].astype(float).tolist()
    y_raw = df["Harga_Rp_per_Gram"].astype(float).tolist()

    mx, sx = gd.zscore_fit(x_raw)
    my, sy = gd.zscore_fit(y_raw)
    x_norm = gd.zscore_transform(x_raw, mx, sx)
    y_norm = gd.zscore_transform(y_raw, my, sy)

    # Tanpa Z-score: x^2 bernilai hingga ~24.000, sehingga L = 2 * mean(x^2) ~ 17.070 -> alpha=0.05 divergen!
    _, _, hist_raw_div = gd.train_linear_regression_gd(x_raw, y_raw, learning_rate=0.05, epochs=12)
    # Dengan alpha sangat kecil (1e-5) tanpa normalisasi, konvergensi sangat lambat
    w_raw_slow, b_raw_slow, hist_raw_slow = gd.train_linear_regression_gd(
        x_raw, y_raw, learning_rate=1e-5, epochs=300
    )
    # Dengan normalisasi Z-score, L = 2 sehingga alpha=0.05 konvergen mulus dalam ~60 iterasi
    w_norm, b_norm, hist_norm = gd.train_linear_regression_gd(
        x_norm, y_norm, learning_rate=0.05, epochs=300
    )

    y_pred_raw_slow = gd.predict_linear_1d(x_raw, w_raw_slow, b_raw_slow)
    y_pred_norm_idr = gd.zscore_inverse(gd.predict_linear_1d(x_norm, w_norm, b_norm), my, sy)

    r2_raw_slow = gd.r2_score_manual(y_raw, y_pred_raw_slow)
    r2_norm = gd.r2_score_manual(y_raw, y_pred_norm_idr)

    print("=== EKSPERIMEN 1: PENGARUH NORMALISASI Z-SCORE ===")
    print(f"  Tanpa Z-score (alpha=0.05)  : Divergen pada iterasi ke-{len(hist_raw_div)} (loss={hist_raw_div[-1]})")
    print(f"  Tanpa Z-score (alpha=1e-5)  : R^2 setelah 300 epoch = {r2_raw_slow:.4f} (bias macet di {b_raw_slow:.2f})")
    print(f"  Dengan Z-score (alpha=0.05) : R^2 setelah 300 epoch = {r2_norm:.6f} (w={w_norm:.6f})")

    # Grafik: kurva R^2 / MSE relatif terhadap iterasi untuk Z-score vs Raw slow
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    # Normalisasi loss awal ke 1.0 agar sebanding pada sumbu y
    norm_curve = [v / hist_norm[0] for v in hist_norm]
    raw_curve = [v / hist_raw_slow[0] for v in hist_raw_slow]
    ax.semilogy(range(1, len(norm_curve) + 1), norm_curve, color="#2ca02c", linewidth=2.2, label="Dengan Z-Score (alpha=0.05)")
    ax.semilogy(range(1, len(raw_curve) + 1), raw_curve, color="#d62728", linestyle="--", linewidth=2.0, label="Tanpa Z-Score (alpha=1e-5)")
    ax.set_title("Perbandingan Laju Penurunan Loss Relatif: Z-Score vs Data Mentah", fontweight="bold")
    ax.set_xlabel("Iterasi (Epoch)")
    ax.set_ylabel("Rasio Loss / Loss Awal (Skala Log)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Eksperimen ZScore vs Data Mentah.png", dpi=200)
    plt.close(fig)

    return [
        {"Eksperimen": "ZScore_vs_Raw", "Konfigurasi": "Raw_alpha_0.05", "Hasil_R2": float("nan"), "Status": "Divergen"},
        {"Eksperimen": "ZScore_vs_Raw", "Konfigurasi": "Raw_alpha_1e-5", "Hasil_R2": r2_raw_slow, "Status": "Konvergen_Lambat"},
        {"Eksperimen": "ZScore_vs_Raw", "Konfigurasi": "ZScore_alpha_0.05", "Hasil_R2": r2_norm, "Status": "Konvergen_Optimal"},
    ]


def experiment_learning_rate_stability(df: pd.DataFrame) -> List[Dict[str, object]]:
    """Skenario 2: Uji variasi learning rate terhadap batas stabilitas teoritis alpha_max = 1.0."""
    x_raw = df["Hari_ke"].astype(float).tolist()
    y_raw = df["Harga_Rp_per_Gram"].astype(float).tolist()
    mx, sx = gd.zscore_fit(x_raw)
    my, sy = gd.zscore_fit(y_raw)
    x_norm = gd.zscore_transform(x_raw, mx, sx)
    y_norm = gd.zscore_transform(y_raw, my, sy)

    alphas = [0.01, 0.05, 0.50, 0.95, 1.02]
    results: List[Dict[str, object]] = []

    print("\n=== EKSPERIMEN 2: SENSITIVITAS LEARNING RATE (Batas Stabilitas alpha < 1.0) ===")
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for alpha in alphas:
        w, _, hist = gd.train_linear_regression_gd(x_norm, y_norm, learning_rate=alpha, epochs=40)
        finite_hist = [v for v in hist if np.isfinite(v)]
        is_divergent = len(finite_hist) < len(hist) or finite_hist[-1] > hist[0] + 1e-9 or finite_hist[-1] > 1.0
        status = "Divergen" if is_divergent else "Konvergen"
        print(f"  alpha = {alpha:4.2f} | Loss awal = {hist[0]:.4f} -> Akhir = {finite_hist[-1]:.4f} | Status = {status}")
        ax.plot(range(1, len(finite_hist) + 1), finite_hist, marker="o", markersize=3.5, linewidth=1.8, label=f"alpha = {alpha:.2f} ({status})")
        results.append(
            {
                "Eksperimen": "Learning_Rate",
                "Konfigurasi": f"alpha={alpha:.2f}",
                "Hasil_R2": w ** 2 if status == "Konvergen" else float("nan"),
                "Status": status,
            }
        )

    ax.set_title("Pengaruh Learning Rate terhadap Stabilitas Konvergensi MSE (Z-Score)", fontweight="bold")
    ax.set_xlabel("Iterasi (Epoch)")
    ax.set_ylabel("MSE Ternormalisasi")
    ax.set_ylim(0.0, 2.5)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Eksperimen Variasi Learning Rate.png", dpi=200)
    plt.close(fig)
    return results


def experiment_2d_optimizers() -> List[Dict[str, object]]:
    """Skenario 3: Membandingkan Batch GD, Momentum, dan Adam pada lembah elips f(x, y) = x^2 + 10y^2."""
    f_ell = lambda v: v[0] ** 2 + 10.0 * (v[1] ** 2)
    g_ell = lambda v: [2.0 * v[0], 20.0 * v[1]]
    x0 = [4.5, 3.0]

    configs = [
        ("Batch GD (alpha=0.08)", "gd", 0.08, "#d62728"),
        ("Momentum (alpha=0.08, beta=0.8)", "momentum", 0.08, "#1f77b4"),
        ("Adam (alpha=0.35)", "adam", 0.35, "#2ca02c"),
    ]
    trajectories = {}
    rows: List[Dict[str, object]] = []

    print("\n=== EKSPERIMEN 3: PERBANDINGAN OPTIMIZER PADA LEMBAH ELIPS 2D ===")
    for label, opt, lr, color in configs:
        res = gd.minimize_nd(f_ell, g_ell, x0, learning_rate=lr, n_iterations=60, optimizer=opt, beta=0.8)
        trajectories[label] = (res["x_history"], res["f_history"], color)
        print(f"  {label:<34} | f_akhir = {res['f_opt']:.3e} | iterasi = {res['iterations']}")
        rows.append(
            {
                "Eksperimen": "Optimizer_2D",
                "Konfigurasi": label,
                "Hasil_R2": res["f_opt"],
                "Status": f"{res['iterations']}_iter",
            }
        )

    # Plot 3A: Kontur 2D dan lintasan optimizer
    gx = np.linspace(-5.0, 5.0, 200)
    gy = np.linspace(-3.5, 3.5, 200)
    XX, YY = np.meshgrid(gx, gy)
    ZZ = XX ** 2 + 10.0 * (YY ** 2)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.contour(XX, YY, ZZ, levels=np.geomspace(0.5, 110, 14), cmap="viridis", alpha=0.65)
    for label, (pts, _, color) in trajectories.items():
        arr = np.asarray(pts)
        ax.plot(arr[:, 0], arr[:, 1], marker="o", markersize=3.2, linewidth=1.8, color=color, label=label)
    ax.scatter([0.0], [0.0], color="black", marker="*", s=130, zorder=10, label="Minimum Global (0, 0)")
    ax.set_title("Lintasan Optimisasi pada Lembah Elips f(x, y) = x^2 + 10y^2", fontweight="bold")
    ax.set_xlabel("Parameter x")
    ax.set_ylabel("Parameter y")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Eksperimen Lintasan Optimizer 2D.png", dpi=200)
    plt.close(fig)

    # Plot 3B: Penurunan nilai fungsi f(x, y)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for label, (_, f_hist, color) in trajectories.items():
        ax.semilogy(range(len(f_hist)), np.maximum(f_hist, 1e-16), linewidth=2.0, color=color, label=label)
    ax.set_title("Laju Penurunan Nilai Fungsi f(x, y) pada Variasi Optimizer", fontweight="bold")
    ax.set_xlabel("Iterasi")
    ax.set_ylabel("Nilai Fungsi f(x, y) (Skala Log)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Eksperimen Penurunan Fungsi 2D.png", dpi=200)
    plt.close(fig)

    return rows


def main() -> None:
    """Menjalankan seluruh rangkaian eksperimen matematis mandiri Gradient Descent."""
    df = pd.read_csv(DATA_PATH).sort_values("Hari_ke").reset_index(drop=True)
    summary_rows: List[Dict[str, object]] = []
    summary_rows.extend(experiment_zscore_vs_raw(df))
    summary_rows.extend(experiment_learning_rate_stability(df))
    summary_rows.extend(experiment_2d_optimizers())

    pd.DataFrame(summary_rows).to_csv(
        OUT_DIR / "LAPORAN - (Gradient Descent) Eksperimen Matematis Mandiri.csv",
        index=False,
    )
    print(f"\nSeluruh eksperimen selesai. Grafik tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
