"""
Perbandingan Solver Metode Euler Mandiri (lib/) melawan SciPy (solve_ivp).

Skrip ini mengevaluasi akurasi (RMSE, Max Error), jumlah evaluasi fungsi f(x, y)
(nfev), serta waktu eksekusi antara solver Euler Eksplisit & Implisit buatan sendiri
(folder lib/) melawan solver produksi `scipy.integrate.solve_ivp` (RK45 adaptif,
BDF implisit, dan Radau implisit) pada dua jenis kasus PDB:

KASUS 1 — PDB NON-STIFF:
    dy/dx = -y + sin(x),   y(0) = 1,   x in [0, 5]
    Solusi eksak: y(x) = 0.5 * (sin(x) - cos(x) + 3 * exp(-x))

KASUS 2 — PDB STIFF:
    dy/dx = -50 * (y - cos(x)),   y(0) = 0,   x in [0, 2]
    Solusi eksak: y(x) = (50 / 2501) * (50 * cos(x) + sin(x)) - (2500 / 2501) * exp(-50 * x)
    Batas stabilitas Explicit Euler: h_kritis = 2 / 50 = 0.04.
    Membuktikan mengapa metode implisit (Backward Euler manual, SciPy BDF, SciPy Radau)
    jauh lebih stabil & hemat evaluasi fungsi dibandingkan metode eksplisit pada PDB stiff.
"""

import importlib
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

euler = importlib.import_module("LIBRARY - (Euler Method) Math Library")
plt.style.use("seaborn-v0_8-whitegrid")


def _benchmark_manual_euler(
    f: Callable[[float, float], float],
    exact: Callable[[float], float],
    x0: float,
    y0: float,
    x_end: float,
    h: float,
    method: str,
    df_dy: Callable[[float, float], float] = None,
    repeats: int = 5,
) -> Dict[str, object]:
    """Mengukur RMSE, MaxErr, jumlah evaluasi fungsi (nfev), dan waktu rata-rata solver lib/."""
    eval_counter = {"count": 0}

    def counted_f(x: float, y: float) -> float:
        eval_counter["count"] += 1
        return f(x, y)

    xs, ys = euler.solve_ode_euler(counted_f, x0, y0, x_end, h, method=method, df_dy=df_dy)
    nfev = eval_counter["count"]

    t0 = time.perf_counter()
    for _ in range(repeats):
        euler.solve_ode_euler(f, x0, y0, x_end, h, method=method, df_dy=df_dy)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    metrics = euler.compute_error_metrics([exact(x) for x in xs], ys)
    return {
        "xs": xs,
        "ys": ys,
        "rmse": metrics["rmse"],
        "max_error": metrics["max_error"],
        "nfev": nfev,
        "time_ms": elapsed_ms,
    }


def _benchmark_scipy_ivp(
    f: Callable[[float, float], float],
    exact: Callable[[float], float],
    x0: float,
    y0: float,
    x_end: float,
    x_eval: np.ndarray,
    method: str,
    repeats: int = 5,
) -> Dict[str, object]:
    """Mengukur RMSE, MaxErr, nfev, dan waktu rata-rata `scipy.integrate.solve_ivp`."""
    f_vec = lambda t, y: [f(t, float(y[0]))]
    sol = solve_ivp(f_vec, (x0, x_end), [y0], method=method, t_eval=x_eval, rtol=1e-6, atol=1e-9)

    t0 = time.perf_counter()
    for _ in range(repeats):
        solve_ivp(f_vec, (x0, x_end), [y0], method=method, t_eval=x_eval, rtol=1e-6, atol=1e-9)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    ys = sol.y[0].tolist()
    metrics = euler.compute_error_metrics([exact(float(x)) for x in sol.t], ys)
    return {
        "xs": sol.t.tolist(),
        "ys": ys,
        "rmse": metrics["rmse"],
        "max_error": metrics["max_error"],
        "nfev": int(sol.nfev),
        "time_ms": elapsed_ms,
    }


def compare_non_stiff() -> None:
    """Kasus 1: Perbandingan pada PDB Non-Stiff dy/dx = -y + sin(x), x in [0, 5]."""
    print("=" * 86)
    print("KASUS 1: PERBANDINGAN PDB NON-STIFF  dy/dx = -y + sin(x), y(0) = 1, x in [0, 5]")
    print("=" * 86)
    f = lambda x, y: -y + math.sin(x)
    df_dy = lambda x, y: -1.0
    exact = lambda x: 0.5 * (math.sin(x) - math.cos(x) + 3.0 * math.exp(-x))
    x_eval = np.linspace(0.0, 5.0, 101)

    results = [
        ("Manual Explicit Euler (h=0.05)", _benchmark_manual_euler(f, exact, 0.0, 1.0, 5.0, 0.05, "explicit")),
        ("Manual Explicit Euler (h=0.01)", _benchmark_manual_euler(f, exact, 0.0, 1.0, 5.0, 0.01, "explicit")),
        ("Manual Backward Euler (h=0.05)", _benchmark_manual_euler(f, exact, 0.0, 1.0, 5.0, 0.05, "backward", df_dy=df_dy)),
        ("SciPy solve_ivp (RK45)", _benchmark_scipy_ivp(f, exact, 0.0, 1.0, 5.0, x_eval, "RK45")),
        ("SciPy solve_ivp (Radau)", _benchmark_scipy_ivp(f, exact, 0.0, 1.0, 5.0, x_eval, "Radau")),
    ]

    print(f"{'Metode':<32} | {'RMSE':>11} | {'Max Error':>11} | {'nfev':>6} | {'Waktu (ms)':>10}")
    print("-" * 86)
    for name, res in results:
        print(f"{name:<32} | {res['rmse']:11.3e} | {res['max_error']:11.3e} | {res['nfev']:6d} | {res['time_ms']:10.3f}")

    # Visualisasi 1 (Terpisah): Kurva solusi PDB Non-Stiff Manual vs SciPy
    x_fine = np.linspace(0.0, 5.0, 300)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(x_fine, [exact(float(x)) for x in x_fine], color="#111111", linewidth=2.4, label="Solusi Eksak")
    ax.plot(results[0][1]["xs"], results[0][1]["ys"], "--", color="#d62728", linewidth=2.0, label="Manual Explicit Euler (h=0.05)")
    ax.plot(results[2][1]["xs"], results[2][1]["ys"], ":", color="#2ca02c", linewidth=2.1, label="Manual Backward Euler (h=0.05)")
    ax.plot(results[3][1]["xs"], results[3][1]["ys"], "o", color="#1f77b4", markersize=3.8, markevery=6, label="SciPy solve_ivp (RK45)")
    ax.plot(results[4][1]["xs"], results[4][1]["ys"], "^", color="#9467bd", markersize=4.0, markevery=8, label="SciPy solve_ivp (Radau)")
    ax.set_title("Perbandingan Solusi PDB Non-Stiff y' = -y + sin(x): Manual vs SciPy", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y(x)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.2, loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Perbandingan Non-Stiff Manual vs SciPy.png", dpi=200)
    plt.close(fig)


def compare_stiff() -> None:
    """Kasus 2: Perbandingan pada PDB Stiff dy/dx = -50*(y - cos(x)), y(0) = 0, x in [0, 2]."""
    print("\n" + "=" * 86)
    print("KASUS 2: PERBANDINGAN PDB STIFF  dy/dx = -50*(y - cos(x)), y(0) = 0  (h_kritis = 0.04)")
    print("=" * 86)
    f = lambda x, y: -50.0 * (y - math.cos(x))
    df_dy = lambda x, y: -50.0
    exact = lambda x: (50.0 / 2501.0) * (50.0 * math.cos(x) + math.sin(x)) - (2500.0 / 2501.0) * math.exp(-50.0 * x)
    x_eval = np.linspace(0.0, 2.0, 201)

    # Uji Explicit di bawah h_kritis (h=0.01) dan di atas h_kritis (h=0.045 -> tidak stabil)
    res_exp_stable = _benchmark_manual_euler(f, exact, 0.0, 0.0, 2.0, 0.01, "explicit")
    res_exp_unstable = _benchmark_manual_euler(f, exact, 0.0, 0.0, 2.0, 0.045, "explicit")
    res_bck_005 = _benchmark_manual_euler(f, exact, 0.0, 0.0, 2.0, 0.05, "backward", df_dy=df_dy)
    res_bck_001 = _benchmark_manual_euler(f, exact, 0.0, 0.0, 2.0, 0.01, "backward", df_dy=df_dy)
    res_rk45 = _benchmark_scipy_ivp(f, exact, 0.0, 0.0, 2.0, x_eval, "RK45")
    res_bdf = _benchmark_scipy_ivp(f, exact, 0.0, 0.0, 2.0, x_eval, "BDF")
    res_radau = _benchmark_scipy_ivp(f, exact, 0.0, 0.0, 2.0, x_eval, "Radau")

    rows: List[Tuple[str, Dict[str, object]]] = [
        ("Manual Explicit (h=0.045 > h_kr)", res_exp_unstable),
        ("Manual Explicit (h=0.01, stabil)", res_exp_stable),
        ("Manual Backward (h=0.05, A-stab)", res_bck_005),
        ("Manual Backward (h=0.01, A-stab)", res_bck_001),
        ("SciPy solve_ivp (RK45 eksplisit)", res_rk45),
        ("SciPy solve_ivp (BDF implisit)", res_bdf),
        ("SciPy solve_ivp (Radau implisit)", res_radau),
    ]

    print(f"{'Metode':<34} | {'RMSE':>11} | {'Max Error':>11} | {'nfev':>6} | {'Waktu (ms)':>10}")
    print("-" * 86)
    for name, res in rows:
        print(f"{name:<34} | {res['rmse']:11.3e} | {res['max_error']:11.3e} | {res['nfev']:6d} | {res['time_ms']:10.3f}")

    # Visualisasi 2 (Terpisah): Kurva Solusi PDB Stiff Manual vs SciPy
    # Tampilkan 10 titik awal Explicit tidak stabil agar lonjakan divergen terlihat tanpa menutup kurva lain
    x_fine = np.linspace(0.0, 2.0, 400)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(x_fine, [exact(float(x)) for x in x_fine], color="#111111", linewidth=2.4, label="Solusi Eksak Stiff")
    ax.plot(
        res_exp_unstable["xs"][:10], res_exp_unstable["ys"][:10],
        "o--", color="#d62728", linewidth=1.8, markersize=4.5, alpha=0.85,
        label="Manual Explicit (h=0.045, Divergen)",
    )
    ax.plot(res_bck_005["xs"], res_bck_005["ys"], "s-", color="#2ca02c", linewidth=2.0, markersize=4.5, label="Manual Backward (h=0.05, Stabil)")
    ax.plot(res_bdf["xs"], res_bdf["ys"], "^", color="#1f77b4", markersize=4.5, markevery=12, label="SciPy BDF (Implisit)")
    ax.plot(res_radau["xs"], res_radau["ys"], "d", color="#9467bd", markersize=4.2, markevery=15, label="SciPy Radau (Implisit)")
    ax.set_title("Perbandingan Solusi PDB Stiff y' = -50(y - cos x): Manual vs SciPy", fontsize=12.3, fontweight="bold", pad=10)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y(x)", fontsize=11)
    ax.set_ylim(-1.6, 1.8)
    ax.legend(frameon=True, fontsize=9.2, loc="lower left")
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Perbandingan Stiff Manual vs SciPy.png", dpi=200)
    plt.close(fig)

    # Visualisasi 3 (Terpisah): Perbandingan Efisiensi Jumlah Evaluasi Fungsi (nfev) pada Kasus Stiff
    eff_items = [
        ("Manual Explicit\n(h = 0.01, stabil)", res_exp_stable, "#d62728"),
        ("SciPy RK45\n(eksplisit adaptif)", res_rk45, "#ff7f0e"),
        ("Manual Backward\n(h = 0.05, Newton)", res_bck_005, "#2ca02c"),
        ("SciPy BDF\n(implisit stiff)", res_bdf, "#1f77b4"),
        ("SciPy Radau\n(implisit stiff)", res_radau, "#9467bd"),
    ]
    labels = [item[0] for item in eff_items]
    nfevs = [int(item[1]["nfev"]) for item in eff_items]
    colors = [item[2] for item in eff_items]
    y_pos = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars = ax.barh(y_pos, nfevs, color=colors, alpha=0.88, height=0.58)
    max_nfev = max(nfevs)
    for bar, (_, res, _) in zip(bars, eff_items):
        w = bar.get_width()
        ax.text(
            w + max_nfev * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"nfev={int(w)} | RMSE={res['rmse']:.2e} | {res['time_ms']:.2f} ms",
            va="center", ha="left", fontsize=9.2, fontweight="bold", color="#222222",
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.8)
    ax.invert_yaxis()
    ax.set_xlim(0, max_nfev * 1.62)
    ax.set_xlabel("Jumlah Evaluasi Fungsi f(x, y) [nfev] — Semakin Kecil Semakin Hemat", fontsize=10.5)
    ax.set_title("Perbandingan Efisiensi Solver pada PDB Stiff y' = -50(y - cos x)", fontsize=12.5, fontweight="bold", pad=10)
    ax.grid(True, axis="x", linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Perbandingan Efisiensi Evaluasi Fungsi.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Menjalankan seluruh perbandingan PDB Non-Stiff dan Stiff antara lib/ dan SciPy."""
    compare_non_stiff()
    compare_stiff()
    print(f"\nVisualisasi perbandingan tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
