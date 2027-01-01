import importlib
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

nd = importlib.import_module("LIBRARY - (Numerical Differentiation) Math Library")


def generate_power_data(n_rows: int = 10080, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n_rows, freq="1min")
    t = np.arange(n_rows, dtype=float)
    power = np.clip(1.2 + 0.7 * np.sin(2 * np.pi * (t - 360) / 1440) + 0.35 * np.cos(4 * np.pi * t / 1440) + rng.normal(0.0, 0.08, n_rows), 0.1, None)

    true_spikes = np.zeros(n_rows, dtype=int)
    for pos in rng.choice(np.arange(150, n_rows - 150), size=60, replace=False):
        power[pos : pos + int(rng.integers(2, 6))] += rng.uniform(1.8, 3.8) * rng.choice([-1.0, 1.0])
        true_spikes[pos] = 1
    for start in rng.choice(np.arange(300, n_rows - 300), size=10, replace=False):
        power[start : start + int(rng.integers(5, 20))] = np.nan
    return pd.Series(power, index=idx, name="Global_active_power"), pd.Series(true_spikes, index=idx, name="true_spike")


def preprocess_series(series: pd.Series, imputation: str = "mean", resample_rule: str | None = None, smooth_window: int = 1):
    s = series.astype(float).sort_index()
    was_na = s.isna()
    if imputation == "mean":
        s_imp = pd.Series(nd.imputasi_mean(s.tolist()), index=s.index)
        valid = pd.Series(True, index=s.index)
    elif imputation == "ffill":
        s_imp = s.ffill().bfill()
        valid = ~was_na
    else:
        s_imp = s.interpolate(method="time", limit_direction="both")
        valid = ~was_na

    if resample_rule:
        s_imp = s_imp.resample(resample_rule).mean().interpolate(method="time")
        valid = valid.resample(resample_rule).min().fillna(False).astype(bool)
    if smooth_window > 1:
        s_imp = pd.Series(nd.moving_average(s_imp.tolist(), smooth_window), index=s_imp.index)
    return s_imp, valid


def diff_forward_detector(s: pd.Series, valid_mask: pd.Series, sigma_mult: float = 2.0, dt: float = 1.0) -> pd.Series:
    deriv = pd.Series(nd.diff_forward(s.tolist(), dt=dt), index=s.index[:-1])
    deriv = deriv.where(valid_mask.iloc[:-1] & valid_mask.shift(-1, fill_value=False).iloc[:-1])
    valid_vals = [x for x in deriv.tolist() if x is not None and x == x]
    if not valid_vals:
        return pd.Series(0, index=s.index)
    mu = nd.hitung_mean(valid_vals)
    thresh = sigma_mult * nd.hitung_std(valid_vals, sample=False)
    pred = (deriv.abs() - mu > thresh).fillna(False).astype(int)
    return pd.concat([pred, pd.Series([0], index=[s.index[-1]])])


def diff_central_mad_detector(s: pd.Series, valid_mask: pd.Series, window: int = 180, z_thresh: float = 3.5) -> pd.Series:
    deriv = pd.Series(nd.diff_central(s.tolist(), dt=1.0), index=s.index).where(valid_mask)
    med = deriv.rolling(window, min_periods=max(10, window // 4)).median()
    mad = (deriv - med).abs().rolling(window, min_periods=max(10, window // 4)).median()
    score = (deriv - med).abs() / (1.4826 * mad.replace(0, np.nan))
    return (score > z_thresh).fillna(False).astype(int)


def evaluate(pred: pd.Series, y_true: pd.Series) -> dict:
    p = pred.fillna(0).astype(int)
    y = y_true.reindex(p.index).fillna(0).astype(int)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {"spike_count": int(p.sum()), "spike_rate_pct": float(p.mean() * 100.0), "precision": prec, "recall": rec, "f1": f1}


def main() -> None:
    print("EKSPERIMEN & EVALUASI DETEKSI LONJAKAN LISTRIK (DIFERENSIASI NUMERIK)")
    raw, y_true = generate_power_data()
    s_base, m_base = preprocess_series(raw, imputation="mean", smooth_window=1)

    # Exp 1: Sigma multiplier sweep
    df1 = pd.DataFrame([{"sigma_mult": k, **evaluate(diff_forward_detector(s_base, m_base, k), y_true)} for k in [1.5, 2.0, 2.5, 3.0, 4.0]])
    df1.to_csv(OUT_DIR / "DATA - (Numerical Differentiation) Eksperimen 1 Threshold Sweep.csv", index=False)

    fig1, ax1 = plt.subplots(figsize=(8.5, 4.6))
    ax1.plot(df1["sigma_mult"], df1["spike_rate_pct"], marker="o", color="tab:blue", label="Spike Rate (%)")
    ax1.set_xlabel("Multiplier (k * sigma)")
    ax1.set_ylabel("Spike Rate (%)", color="tab:blue")
    ax1_t = ax1.twinx()
    ax1_t.plot(df1["sigma_mult"], df1["f1"], marker="s", color="tab:orange", label="F1-Score")
    ax1_t.set_ylabel("F1-Score", color="tab:orange")
    ax1.set_title("Sensitivitas Multiplier Threshold terhadap Spike Rate dan F1", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Numerical Differentiation) Eksperimen 1 Threshold Sweep.png", dpi=150)
    plt.close(fig1)

    # Exp 2: Algorithm comparison
    s_lin, m_lin = preprocess_series(raw, imputation="linear", smooth_window=3)
    deriv_feat = np.column_stack([s_lin.to_numpy(), np.array(nd.diff_central(s_lin.tolist(), 1.0))])
    detectors = {
        "forward_diff_2sigma": lambda: diff_forward_detector(s_base, m_base, 2.0),
        "central_mad_3.5": lambda: diff_central_mad_detector(s_lin, m_lin),
        "isolation_forest": lambda: pd.Series((IsolationForest(contamination=0.01, random_state=42).fit_predict(deriv_feat) == -1).astype(int), index=s_lin.index),
        "lof": lambda: pd.Series((LocalOutlierFactor(n_neighbors=35, contamination=0.01).fit_predict(deriv_feat) == -1).astype(int), index=s_lin.index),
    }
    rows2 = []
    for name, fn in detectors.items():
        t0 = time.perf_counter()
        rows2.append({"algorithm": name, "runtime_ms": (time.perf_counter() - t0) * 1000, **evaluate(fn(), y_true)})
    df2 = pd.DataFrame(rows2)
    df2.to_csv(OUT_DIR / "DATA - (Numerical Differentiation) Eksperimen 2 Perbandingan Algoritma.csv", index=False)

    fig2, ax2 = plt.subplots(figsize=(8.8, 4.8))
    x2, w = np.arange(len(df2)), 0.25
    ax2.bar(x2 - w, df2["precision"], w, label="Precision")
    ax2.bar(x2, df2["recall"], w, label="Recall")
    ax2.bar(x2 + w, df2["f1"], w, label="F1-Score")
    ax2.set_xticks(x2, df2["algorithm"], rotation=15, ha="right")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Perbandingan Performa Algoritma Deteksi Lonjakan", fontweight="bold")
    ax2.set_ylabel("Skor")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Numerical Differentiation) Eksperimen 2 Perbandingan Algoritma.png", dpi=150)
    plt.close(fig2)

    # Exp 3: Temporal resolution
    rows3 = []
    for rule, dt in [("1min", 1.0), ("5min", 5.0), ("15min", 15.0), ("60min", 60.0)]:
        sr, mr = preprocess_series(raw, imputation="linear", resample_rule=rule, smooth_window=1)
        rows3.append({"resample_rule": rule, **evaluate(diff_forward_detector(sr, mr, 2.0, dt), y_true.resample(rule).max())})
    df3 = pd.DataFrame(rows3)
    df3.to_csv(OUT_DIR / "DATA - (Numerical Differentiation) Eksperimen 3 Resolusi Temporal.csv", index=False)

    fig3, ax3 = plt.subplots(figsize=(8, 4.5))
    ax3.plot(df3["resample_rule"], df3["spike_count"], marker="o", color="tab:purple", linewidth=2)
    ax3.set_title("Pengaruh Resolusi Temporal terhadap Jumlah Lonjakan", fontweight="bold")
    ax3.set_xlabel("Resolusi Resampling")
    ax3.set_ylabel("Jumlah Lonjakan Terdeteksi")
    ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(VIS_DIR / "VISUALISASI - (Numerical Differentiation) Eksperimen 3 Resolusi Temporal.png", dpi=150)
    plt.close(fig3)

    # Exp 4: Ablation (Imputation x Smoothing)
    rows4 = []
    for imp in ["mean", "ffill", "linear"]:
        for win in [1, 3, 7, 15]:
            sa, ma = preprocess_series(raw, imputation=imp, smooth_window=win)
            rows4.append({"imputation": imp, "smooth_window": win, **evaluate(diff_forward_detector(sa, ma, 2.0), y_true)})
    df4 = pd.DataFrame(rows4)
    df4.to_csv(OUT_DIR / "DATA - (Numerical Differentiation) Eksperimen 4 Ablasi Imputasi Smoothing.csv", index=False)
    pivot = df4.pivot(index="imputation", columns="smooth_window", values="f1")

    fig4, ax4 = plt.subplots(figsize=(7.8, 4.5))
    im = ax4.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
    ax4.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax4.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax4.text(j, i, f"{pivot.values[i, j]:.3f}", ha="center", va="center", color="black", fontsize=9)
    fig4.colorbar(im, ax=ax4, label="F1-Score")
    ax4.set_title("Ablasi Imputasi vs Smoothing Window (F1-Score)", fontweight="bold")
    ax4.set_xlabel("Smoothing Window")
    ax4.set_ylabel("Metode Imputasi")
    fig4.tight_layout()
    fig4.savefig(VIS_DIR / "VISUALISASI - (Numerical Differentiation) Eksperimen 4 Ablasi Imputasi Smoothing.png", dpi=150)
    plt.close(fig4)
    print(f"Laporan CSV di: {OUT_DIR}\nVisualisasi di: {VIS_DIR}")


if __name__ == "__main__":
    main()
