"""Perbandingan Implementasi: Metode Euler Mandiri vs Library SciPy pada Gerak Pegas.

Membandingkan solver Metode Euler Eksplisit dan Symplectic mandiri (`lib/`)
melawan solver adaptif orde tinggi `scipy.integrate.solve_ivp` (`RK45` dan
`DOP853`) pada sistem gerak pegas (k = 10 N/m, m = 0.1 kg, t = 0..2*pi).

RUMUS MATEMATIS:
- Sistem PDB Gerak Pegas Orde 1:
    dy/dt = [v, -(k / m) * x]^T,   dengan y(0) = [0.2, 0]^T
- Solusi Analitik Eksak:
    x(t) = 0.2 * cos(10 * t)
"""

from __future__ import annotations

import importlib
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

euler = importlib.import_module("LIBRARY - (Euler Method) Math Library")


def run_benchmark() -> pd.DataFrame:
    """Menjalankan perbandingan akurasi, evaluasi fungsi, dan waktu antara Euler vs SciPy."""
    k, m, x0, v0 = 10.0, 0.1, 0.2, 0.0
    t_max = 2.0 * math.pi
    t_eval = np.linspace(0.0, t_max, 2001)
    x_exact_eval = x0 * np.cos(math.sqrt(k / m) * t_eval)

    def spring_rhs(t: float, state: np.ndarray) -> List[float]:
        return [float(state[1]), -(k / m) * float(state[0])]

    rows: List[Dict[str, object]] = []
    curves: Dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. Euler Eksplisit Mandiri (h = 0.001)
    t0 = time.perf_counter()
    res_e1 = euler.solve_spring_euler(k=k, m=m, x0=x0, v0=v0, t0=0.0, t_max=t_max, h=0.001)
    dt_e1 = (time.perf_counter() - t0) * 1000.0
    xe1_ex, _ = euler.spring_exact_solution(res_e1["t"], k=k, m=m, x0=x0, v0=v0)
    m_e1 = euler.compute_error_metrics(xe1_ex, res_e1["x"])
    rows.append({"Metode": "Euler Eksplisit (h=0.001)", "RMSE_m": m_e1["rmse"], "MaxErr_m": m_e1["max_error"], "Evaluasi": len(res_e1["t"]) - 1, "Waktu_ms": dt_e1})
    curves["Euler Eksplisit (h=0.001)"] = (np.asarray(res_e1["t"]), np.asarray(res_e1["x"]))

    # 2. Euler Symplectic Mandiri (h = 0.001)
    t0 = time.perf_counter()
    res_s1 = euler.solve_spring_symplectic(k=k, m=m, x0=x0, v0=v0, t0=0.0, t_max=t_max, h=0.001)
    dt_s1 = (time.perf_counter() - t0) * 1000.0
    xs1_ex, _ = euler.spring_exact_solution(res_s1["t"], k=k, m=m, x0=x0, v0=v0)
    m_s1 = euler.compute_error_metrics(xs1_ex, res_s1["x"])
    rows.append({"Metode": "Euler Symplectic (h=0.001)", "RMSE_m": m_s1["rmse"], "MaxErr_m": m_s1["max_error"], "Evaluasi": len(res_s1["t"]) - 1, "Waktu_ms": dt_s1})
    curves["Euler Symplectic (h=0.001)"] = (np.asarray(res_s1["t"]), np.asarray(res_s1["x"]))

    # 3. SciPy solve_ivp (RK45)
    t0 = time.perf_counter()
    sol_rk45 = solve_ivp(spring_rhs, (0.0, t_max), [x0, v0], method="RK45", t_eval=t_eval, rtol=1e-6, atol=1e-9)
    dt_rk45 = (time.perf_counter() - t0) * 1000.0
    m_rk45 = euler.compute_error_metrics(x_exact_eval.tolist(), sol_rk45.y[0].tolist())
    rows.append({"Metode": "SciPy solve_ivp (RK45)", "RMSE_m": m_rk45["rmse"], "MaxErr_m": m_rk45["max_error"], "Evaluasi": int(sol_rk45.nfev), "Waktu_ms": dt_rk45})
    curves["SciPy solve_ivp (RK45)"] = (sol_rk45.t, sol_rk45.y[0])

    # 4. SciPy solve_ivp (DOP853)
    t0 = time.perf_counter()
    sol_dop = solve_ivp(spring_rhs, (0.0, t_max), [x0, v0], method="DOP853", t_eval=t_eval, rtol=1e-9, atol=1e-12)
    dt_dop = (time.perf_counter() - t0) * 1000.0
    m_dop = euler.compute_error_metrics(x_exact_eval.tolist(), sol_dop.y[0].tolist())
    rows.append({"Metode": "SciPy solve_ivp (DOP853)", "RMSE_m": m_dop["rmse"], "MaxErr_m": m_dop["max_error"], "Evaluasi": int(sol_dop.nfev), "Waktu_ms": dt_dop})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "LAPORAN - (Euler Method) Perbandingan Manual vs SciPy.csv", index=False)

    print("=== PERBANDINGAN METODE EULER MANDIRI VS SCIPY (GERAK PEGAS) ===")
    print(df.to_string(index=False))

    # Plot 1: Perbandingan RMSE (skala log)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars = ax.bar(df["Metode"], df["RMSE_m"], color=["#d62728", "#1f77b4", "#2ca02c", "#9467bd"], width=0.52)
    ax.set_yscale("log")
    ax.set_title("Perbandingan Akurasi RMSE Gerak Pegas: Euler Mandiri vs SciPy", fontweight="bold")
    ax.set_ylabel("RMSE Simpangan (meter, Skala Log)")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(True, axis="y", which="both", linestyle=":", alpha=0.6)
    for bar, val in zip(bars, df["RMSE_m"]):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val * 1.4, f"{val:.2e}", ha="center", va="bottom", fontsize=9.0)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Perbandingan Akurasi Manual vs SciPy.png", dpi=200)
    plt.close(fig)

    # Plot 2: Perbandingan jumlah evaluasi fungsi
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars2 = ax.bar(df["Metode"], df["Evaluasi"], color=["#d62728", "#1f77b4", "#2ca02c", "#9467bd"], width=0.52)
    ax.set_title("Perbandingan Jumlah Evaluasi Fungsi pada Gerak Pegas", fontweight="bold")
    ax.set_ylabel("Jumlah Evaluasi Fungsi")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    for bar, val in zip(bars2, df["Evaluasi"]):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 120, str(int(val)), ha="center", va="bottom", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Perbandingan Evaluasi Fungsi Manual vs SciPy.png", dpi=200)
    plt.close(fig)

    return df


def main() -> None:
    """Titik masuk utama skrip perbandingan."""
    run_benchmark()
    print(f"\nLaporan & grafik perbandingan tersimpan di: {OUT_DIR} dan {VIS_DIR}")


if __name__ == "__main__":
    main()
