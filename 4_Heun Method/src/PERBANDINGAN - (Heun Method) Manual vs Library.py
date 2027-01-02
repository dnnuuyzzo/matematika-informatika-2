"""
Perbandingan Implementasi Mandiri Metode Heun vs SciPy (solve_ivp RK23 dan RK45).

Skrip ini membandingkan kinerja implementasi Metode Heun mandiri dengan ukuran langkah
tetap h = 0.1 s dan h = 0.01 s terhadap solver adaptif pustaka standar
scipy.integrate.solve_ivp metode RK23 dan RK45 pada sistem osilator harmonik
teredam m = 5.0 kg, k = 26.8 N/m, b = 0.9 Ns/m, x0 = 0.56 m, v0 = 10.0 m/s,
t in [0, 20] s.

Aspek yang dibandingkan:
1. Akurasi numerik terhadap solusi analitik eksak (RMSE dan Max Absolute Error).
2. Jumlah evaluasi fungsi turunan (nfev).
3. Waktu eksekusi rata-rata dalam milidetik.

RUMUS MATEMATIS:
- Sistem PDB uji:
      dx/dt = v,   dv/dt = -(b / m) * v - (k / m) * x
- Jumlah evaluasi fungsi Metode Heun langkah tetap dengan N langkah:
      nfev_Heun = 2 * N   (k_1 dan k_2 di setiap langkah)
- Metrik RMSE:
      RMSE = sqrt((1 / M) * sum_{i=1}^M (x_eksak(t_i) - x_numerik(t_i))^2)
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

heun = importlib.import_module("LIBRARY - (Heun Method) Math Library")


def benchmark_solvers() -> List[Dict[str, object]]:
    """Menjalankan tolok ukur Heun mandiri vs SciPy RK23 dan RK45 pada grid evaluasi bersama."""
    m, k, b = 5.0, 26.8, 0.9
    x0, v0 = 0.56, 10.0
    t0, t_end = 0.0, 20.0
    t_eval = np.linspace(t0, t_end, 201)  # Grid evaluasi setiap 0.1 s
    x_exact_eval = np.array(
        [heun.exact_damped_oscillator(float(t), x0, v0, m, k, b)[0] for t in t_eval]
    )

    def f_manual(t: float, s: list[float]) -> list[float]:
        return heun.damped_oscillator_ode(t, s, m, k, b)

    def f_scipy(t: float, s: np.ndarray) -> list[float]:
        return [float(s[1]), -(b / m) * float(s[1]) - (k / m) * float(s[0])]

    results: List[Dict[str, object]] = []
    repeats = 15

    # 1. Heun Mandiri (h = 0.1 s dan h = 0.01 s)
    for h_val in [0.1, 0.01]:
        t_start = time.perf_counter()
        ts_h, st_h = [], []
        for _ in range(repeats):
            ts_h, st_h = heun.solve_system_heun(f_manual, t0, [x0, v0], t_end, h_val)
        elapsed_ms = ((time.perf_counter() - t_start) / repeats) * 1000.0

        # Sampling pada grid t_eval (0.1 s)
        stride = max(1, round(0.1 / h_val))
        x_sampled = np.array([st_h[i][0] for i in range(0, len(st_h), stride)])
        abs_err = np.abs(x_exact_eval - x_sampled)
        met = heun.compute_error_metrics(x_exact_eval.tolist(), x_sampled.tolist())
        n_steps = len(ts_h) - 1
        results.append(
            {
                "name": f"Heun Mandiri (h={h_val})",
                "t_eval": t_eval,
                "abs_err": abs_err,
                "rmse": met["rmse"],
                "max_abs_err": met["max_abs_error"],
                "nfev": 2 * n_steps,
                "time_ms": elapsed_ms,
            }
        )

    # 2. SciPy solve_ivp (RK23 dan RK45)
    for method in ["RK23", "RK45"]:
        t_start = time.perf_counter()
        sol = None
        for _ in range(repeats):
            sol = solve_ivp(
                f_scipy,
                (t0, t_end),
                [x0, v0],
                method=method,
                t_eval=t_eval,
                rtol=1e-6,
                atol=1e-9,
            )
        elapsed_ms = ((time.perf_counter() - t_start) / repeats) * 1000.0
        assert sol is not None and sol.success
        x_sp = sol.y[0]
        abs_err = np.abs(x_exact_eval - x_sp)
        met = heun.compute_error_metrics(x_exact_eval.tolist(), x_sp.tolist())
        results.append(
            {
                "name": f"SciPy {method} (adaptif)",
                "t_eval": t_eval,
                "abs_err": abs_err,
                "rmse": met["rmse"],
                "max_abs_err": met["max_abs_error"],
                "nfev": int(sol.nfev),
                "time_ms": elapsed_ms,
            }
        )

    return results


def plot_comparisons(results: List[Dict[str, object]]) -> tuple[Path, Path]:
    """Menyimpan dua grafik perbandingan terpisah di folder visualisasi."""
    colors = ["#C0392B", "#D35400", "#1F618D", "#27AE60"]

    # Grafik 1: Evolusi Galat Absolut (skala log) terhadap Waktu
    fig1, ax1 = plt.subplots(figsize=(8.8, 5.2))
    for item, color in zip(results, colors):
        err_safe = np.maximum(item["abs_err"], 1e-16)
        ax1.semilogy(
            item["t_eval"],
            err_safe,
            linewidth=1.9,
            color=color,
            label=f"{item['name']} (RMSE={item['rmse']:.2e} m)",
        )
    ax1.set_title(
        "Perbandingan Akurasi: Heun Mandiri vs SciPy (RK23 & RK45) pada Osilator Teredam",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Waktu t (s)", fontsize=10.5)
    ax1.set_ylabel("Galat Absolut |x_eksak - x_numerik| (m, skala log)", fontsize=10.5)
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", frameon=True, fontsize=9.0)
    fig1.tight_layout()
    p1 = VIS_DIR / "VISUALISASI - (Heun Method) Perbandingan Akurasi Manual vs SciPy.png"
    fig1.savefig(p1, dpi=200)
    plt.close(fig1)

    # Grafik 2: Efisiensi (Jumlah Evaluasi Fungsi vs RMSE pada bidang log-log)
    fig2, ax2 = plt.subplots(figsize=(8.8, 5.2))
    annot_offsets = [
        (10, 6, "left"),
        (10, 6, "left"),
        (-10, 8, "right"),
        (10, 6, "left"),
    ]
    for item, color, (ox, oy, ha_align) in zip(results, colors, annot_offsets):
        ax2.scatter(
            [item["nfev"]],
            [item["rmse"]],
            s=130,
            color=color,
            edgecolors="#1B2631",
            linewidth=1.0,
            zorder=4,
            label=f"{item['name']} (nfev={item['nfev']}, {item['time_ms']:.2f} ms)",
        )
        ax2.annotate(
            item["name"],
            (item["nfev"], item["rmse"]),
            textcoords="offset points",
            xytext=(ox, oy),
            ha=ha_align,
            fontsize=8.8,
        )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    nfev_min = min(int(item["nfev"]) for item in results)
    nfev_max = max(int(item["nfev"]) for item in results)
    ax2.set_xlim(nfev_min * 0.6, nfev_max * 2.2)
    ax2.set_title(
        "Efisiensi Komputasi: Jumlah Evaluasi Fungsi (nfev) vs RMSE Osilator Teredam",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Jumlah Evaluasi Fungsi nfev (skala log)", fontsize=10.5)
    ax2.set_ylabel("RMSE Simpangan (m, skala log)", fontsize=10.5)
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.8)
    fig2.tight_layout()
    p2 = (
        VIS_DIR
        / "VISUALISASI - (Heun Method) Perbandingan Evaluasi Fungsi Manual vs SciPy.png"
    )
    fig2.savefig(p2, dpi=200)
    plt.close(fig2)

    return p1, p2


def main() -> None:
    """Menjalankan perbandingan dan menampilkan ringkasan hasil tolok ukur."""
    results = benchmark_solvers()
    print("[PERBANDINGAN METODE HEUN MANDIRI vs SCIPY RK23 DAN RK45]")
    print(
        f"{'Solver':<26} | {'RMSE [m]':>12} | {'MaxAbsErr [m]':>14} | "
        f"{'nfev':>7} | {'Waktu [ms]':>10}"
    )
    print("-" * 82)
    for item in results:
        print(
            f"{item['name']:<26} | {item['rmse']:12.4e} | "
            f"{item['max_abs_err']:14.4e} | {item['nfev']:7d} | {item['time_ms']:10.3f}"
        )
    print("-" * 82)

    p1, p2 = plot_comparisons(results)
    print(f"Visualisasi tersimpan:\n  - {p1}\n  - {p2}")


if __name__ == "__main__":
    main()
