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

mc = importlib.import_module("LIBRARY - (Monte Carlo Integration) Math Library")


def load_dataset() -> pd.DataFrame:
    return pd.DataFrame({
        "Bulan": ["April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember", "Januari", "Februari", "Maret"],
        "Jumlah_Antrian": [680, 725, 681, 590, 751, 725, 630, 721, 730, 746, 561, 666],
    })


def sample_monte_carlo(values: np.ndarray, u_samples: np.ndarray, round_dp: bool = True) -> np.ndarray:
    probs = np.round(values / np.sum(values), 3) if round_dp else (values / np.sum(values))
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    indices = np.clip(np.searchsorted(cdf, u_samples, side="left"), 0, len(values) - 1)
    return values[indices]


def exp1_lcm_tuning(df: pd.DataFrame) -> pd.DataFrame:
    y_true = df["Jumlah_Antrian"].values
    configs = [
        {"Nama": "Default (m=96, Z0=1)", "a": 25, "c": 15, "m": 96, "z0": 1},
        {"Nama": "Seed Z0=7", "a": 25, "c": 15, "m": 96, "z0": 7},
        {"Nama": "Seed Z0=42", "a": 25, "c": 15, "m": 96, "z0": 42},
        {"Nama": "Modulus Besar (m=1000)", "a": 137, "c": 211, "m": 1000, "z0": 17},
        {"Nama": "Full Period (m=1024)", "a": 1664525 % 1024 | 1, "c": 1013904223 % 1024 | 1, "m": 1024, "z0": 5},
    ]
    rows = []
    for cfg in configs:
        z = mc.lcm_generate(len(y_true), cfg["a"], cfg["c"], cfg["m"], cfg["z0"])
        y_pred = sample_monte_carlo(y_true, np.array(z) / cfg["m"], round_dp=True)
        rows.append({**cfg, **mc.compute_metrics(y_true.tolist(), y_pred.tolist()), "Unique_Z": len(np.unique(z))})
    return pd.DataFrame(rows)


def exp2_multirun_convergence(df: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y_true = df["Jumlah_Antrian"].values
    rows = []
    for n_runs in [10, 50, 100, 500, 1000]:
        preds = sample_monte_carlo(y_true, rng.random((n_runs, len(y_true))), round_dp=False)
        totals = preds.sum(axis=1)
        accs = np.minimum(totals, y_true.sum()) / np.maximum(totals, y_true.sum()) * 100.0
        rows.append({
            "N_Iterasi": n_runs,
            "Mean_Total_HS": float(np.mean(totals)),
            "Mean_Akurasi_%": float(np.mean(accs)),
            "CI95_Low_%": float(np.percentile(accs, 2.5)),
            "CI95_High_%": float(np.percentile(accs, 97.5)),
        })
    return pd.DataFrame(rows)


def exp3_model_comparison(df: pd.DataFrame):
    y = df["Jumlah_Antrian"].values.astype(float)
    n = len(y)
    u_lcm = np.array(mc.lcm_generate(n, 25, 15, 96, 1)) / 96.0
    pred_mc_lcm = sample_monte_carlo(y, u_lcm, round_dp=True)
    pred_mc_exp = sample_monte_carlo(y, np.random.default_rng(2026).random((1000, n)), round_dp=False).mean(axis=0)
    pred_mean = np.full(n, np.mean(y))
    pred_ma = np.array([y[0] if i == 0 else np.mean(y[max(0, i - 3):i]) for i in range(n)])
    pred_ses = np.zeros(n)
    pred_ses[0] = y[0]
    for i in range(1, n):
        pred_ses[i] = 0.3 * y[i - 1] + 0.7 * pred_ses[i - 1]
    t = np.arange(n)
    slope, intercept = np.polyfit(t, y, 1)
    pred_lin = slope * t + intercept

    models = {
        "Monte Carlo (LCM)": pred_mc_lcm,
        "Monte Carlo (Mean 1000x)": pred_mc_exp,
        "Naive Mean": pred_mean,
        "Moving Average (k=3)": pred_ma,
        "Exponential Smoothing": pred_ses,
        "Linear Regression": pred_lin,
    }
    rows = [{"Model": name, **mc.compute_metrics(y.tolist(), pred.tolist())} for name, pred in models.items()]
    return pd.DataFrame(rows), models


def exp4_ablation(df: pd.DataFrame) -> pd.DataFrame:
    y = df["Jumlah_Antrian"].values.astype(float)
    n = len(y)
    u_lcm = np.array(mc.lcm_generate(n, 25, 15, 96, 1)) / 96.0
    u_np = np.random.default_rng(2026).random(n)
    variants = [
        ("LCM + DP 3 Desimal", u_lcm, True),
        ("LCM + DP Penuh", u_lcm, False),
        ("NumPy RNG + DP 3 Desimal", u_np, True),
        ("NumPy RNG + DP Penuh", u_np, False),
    ]
    return pd.DataFrame([{"Konfigurasi": lbl, **mc.compute_metrics(y.tolist(), sample_monte_carlo(y, u, rd).tolist())} for lbl, u, rd in variants])


def exp5_sensitivity(df: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_y = df["Jumlah_Antrian"].values.astype(float)
    u_fixed = rng.random((500, len(base_y)))
    scenarios = [
        ("Asli", base_y),
        ("Noise std=20", np.clip(base_y + rng.normal(0, 20, len(base_y)), 1, None)),
        ("Noise std=50", np.clip(base_y + rng.normal(0, 50, len(base_y)), 1, None)),
        ("Noise std=80", np.clip(base_y + rng.normal(0, 80, len(base_y)), 1, None)),
        ("Lonjakan +20% Q4", np.array([v * 1.2 if i >= 8 else v for i, v in enumerate(base_y)])),
    ]
    rows = []
    for name, ys in scenarios:
        preds = sample_monte_carlo(ys, u_fixed, round_dp=False)
        totals = preds.sum(axis=1)
        accs = np.minimum(totals, ys.sum()) / np.maximum(totals, ys.sum()) * 100.0
        rows.append({"Skenario": name, "Mean_Akurasi_%": float(np.mean(accs)), "Mean_MAE": float(np.mean(np.abs(preds - ys)))})
    return pd.DataFrame(rows)


def _save_bar(x_vals, y_vals, title: str, ylabel: str, color: str, fname: str, horizontal: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    if horizontal:
        ax.barh(x_vals, y_vals, color=color, alpha=0.85)
        ax.set_xlabel(ylabel)
        ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    else:
        ax.bar(x_vals, y_vals, color=color, alpha=0.85)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=18, labelsize=8.5)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / f"VISUALISASI - (Monte Carlo Integration) {fname}", dpi=150)
    plt.close(fig)


def main() -> None:
    df = load_dataset()
    e1 = exp1_lcm_tuning(df)
    e2 = exp2_multirun_convergence(df)
    e3, models_pred = exp3_model_comparison(df)
    e4 = exp4_ablation(df)
    e5 = exp5_sensitivity(df)

    print("[EKSPERIMEN 1] Tuning LCM:\n", e1[["Nama", "Akurasi_%", "MAPE_%"]].to_string(index=False))
    print("\n[EKSPERIMEN 2] Multi-Run Konvergensi:\n", e2.to_string(index=False))
    print("\n[EKSPERIMEN 3] Perbandingan Model:\n", e3[["Model", "Akurasi_%", "RMSE"]].to_string(index=False))
    print("\n[EKSPERIMEN 4] Ablasi:\n", e4[["Konfigurasi", "Akurasi_%", "MAPE_%"]].to_string(index=False))
    print("\n[EKSPERIMEN 5] Sensitivitas:\n", e5.to_string(index=False))

    _save_bar(e1["Nama"], e1["MAPE_%"], "Eksperimen 1: Variasi Parameter LCM (MAPE)", "MAPE (%)", "#4c72b0", "Eksperimen 1 LCM Tuning MAPE.png")
    _save_bar(e1["Nama"], e1["Akurasi_%"], "Eksperimen 1: Variasi Parameter LCM (Akurasi)", "Akurasi (%)", "#55a868", "Eksperimen 1 LCM Tuning Akurasi.png")

    x2 = np.arange(len(e2))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x2, e2["Mean_Akurasi_%"], marker="o", color="#c44e52", linewidth=2, label="Mean Akurasi (%)")
    ax.fill_between(x2, e2["CI95_Low_%"], e2["CI95_High_%"], color="#c44e52", alpha=0.2, label="CI 95%")
    ax.set_xticks(x2, [str(n) for n in e2["N_Iterasi"]])
    ax.set_title("Eksperimen 2: Konvergensi Akurasi Multi-Run", fontweight="bold")
    ax.set_xlabel("Jumlah Iterasi (N)")
    ax.set_ylabel("Akurasi (%)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Monte Carlo Integration) Eksperimen 2 MultiRun Konvergensi.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x2, e2["Mean_Total_HS"], marker="s", color="#1f77b4", linewidth=2, label="Mean Total HS")
    ax.axhline(df["Jumlah_Antrian"].sum(), color="#2ca02c", linestyle="--", label=f"Total Aktual ({df['Jumlah_Antrian'].sum()})")
    ax.set_xticks(x2, [str(n) for n in e2["N_Iterasi"]])
    ax.set_title("Eksperimen 2: Konvergensi Total Simulasi", fontweight="bold")
    ax.set_xlabel("Jumlah Iterasi (N)")
    ax.set_ylabel("Total Antrian")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Monte Carlo Integration) Eksperimen 2 MultiRun Total HS.png", dpi=150)
    plt.close(fig)

    _save_bar(e3["Model"], e3["RMSE"], "Eksperimen 3: Perbandingan Model (RMSE)", "RMSE", "#55a868", "Eksperimen 3 Model Comparison RMSE.png", horizontal=True)
    _save_bar(e3["Model"], e3["Akurasi_%"], "Eksperimen 3: Perbandingan Model (Akurasi)", "Akurasi (%)", "#4c72b0", "Eksperimen 3 Model Comparison Akurasi.png", horizontal=True)

    fig, ax = plt.subplots(figsize=(9.5, 5))
    x4 = np.arange(len(df))
    ax.plot(x4, df["Jumlah_Antrian"], marker="o", linewidth=2, label="Data Aktual", color="#1f77b4")
    ax.plot(x4, models_pred["Monte Carlo (LCM)"], linestyle="--", marker="s", label="MC (LCM)", color="#ff7f0e")
    ax.plot(x4, models_pred["Exponential Smoothing"], linestyle="-.", label="SES (a=0.3)", color="#2ca02c")
    ax.plot(x4, models_pred["Linear Regression"], linestyle=":", label="Linear Reg", color="#9467bd")
    ax.set_xticks(x4, df["Bulan"], rotation=30, ha="right")
    ax.set_title("Eksperimen 3: Perbandingan Kurva Prediksi per Bulan", fontweight="bold")
    ax.set_ylabel("Jumlah Antrian")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Monte Carlo Integration) Eksperimen 3 Kurva Prediksi.png", dpi=150)
    plt.close(fig)

    _save_bar(e4["Konfigurasi"], e4["Akurasi_%"], "Eksperimen 4: Ablasi (Akurasi %)", "Akurasi (%)", "#c44e52", "Eksperimen 4 Ablasi Akurasi.png")
    _save_bar(e4["Konfigurasi"], e4["MAPE_%"], "Eksperimen 4: Ablasi (MAPE %)", "MAPE (%)", "#4c72b0", "Eksperimen 4 Ablasi MAPE.png")
    _save_bar(e5["Skenario"], e5["Mean_Akurasi_%"], "Eksperimen 5: Sensitivitas (Akurasi %)", "Mean Akurasi (%)", "#55a868", "Eksperimen 5 Sensitivitas Akurasi.png")
    _save_bar(e5["Skenario"], e5["Mean_MAE"], "Eksperimen 5: Sensitivitas (MAE)", "Mean MAE", "#ff7f0e", "Eksperimen 5 Sensitivitas MAE.png")
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
