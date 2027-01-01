"""Implementasi Utama: Simulasi Gerak Pegas dengan Metode Euler.

Mensimulasikan gerak harmonik sederhana pada sistem massa-pegas (k = 10 N/m,
m = 0.1 kg, x0 = 0.2 m, v0 = 0 m/s) selama t dalam [0, 2*pi] menggunakan
Metode Euler Eksplisit pada variasi langkah waktu h = 0.1, 0.001, dan 0.00001,
serta membandingkan akurasinya terhadap solusi analitik eksak.

RUMUS MATEMATIS:
- Hukum Hooke & Hukum II Newton:
    m * (d^2x / dt^2) = -k * x   ==>   dx/dt = v,   dv/dt = a = -(k / m) * x
- Iterasi Metode Euler Eksplisit:
    x_{i+1} = x_i + h * v_i
    v_{i+1} = v_i + h * a_i
    a_{i+1} = -(k / m) * x_{i+1}
    t_{i+1} = t_i + h
- Solusi Analitik Eksak (omega = sqrt(k / m) = 10 rad/s):
    x(t) = x_0 * cos(omega * t)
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

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

euler = importlib.import_module("LIBRARY - (Euler Method) Math Library")


def run_spring_simulations() -> Dict[float, Dict[str, object]]:
    """Menjalankan simulasi gerak pegas untuk h = 0.1, 0.001, dan 0.00001."""
    k, m, x0, v0 = 10.0, 0.1, 0.2, 0.0
    t_max = 2.0 * math.pi
    hs = [0.1, 0.001, 0.00001]

    print("=== SIMULASI GERAK PEGAS DENGAN METODE EULER ===")
    print(f"Parameter: k = {k} N/m | m = {m} kg | omega = {math.sqrt(k/m):.1f} rad/s | x0 = {x0} m | t_max = {t_max:.5f} s\n")
    print(f"{'Langkah h':>10} | {'Iterasi':>8} | {'Maks |x| (m)':>14} | {'RMSE (m)':>12} | {'Galat Akhir':>12} | {'Waktu (ms)':>10}")
    print("-" * 82)

    results: Dict[float, Dict[str, object]] = {}
    summary_rows: List[Dict[str, object]] = []

    for h in hs:
        t0_cpu = time.perf_counter()
        sim = euler.solve_spring_euler(k=k, m=m, x0=x0, v0=v0, t0=0.0, t_max=t_max, h=h)
        dt_ms = (time.perf_counter() - t0_cpu) * 1000.0

        x_exact, _ = euler.spring_exact_solution(sim["t"], k=k, m=m, x0=x0, v0=v0)
        metrics = euler.compute_error_metrics(x_exact, sim["x"])
        energies = euler.spring_mechanical_energy(sim["x"], sim["v"], k=k, m=m)
        max_amp = max(abs(val) for val in sim["x"])

        results[h] = {
            "t": sim["t"],
            "x": sim["x"],
            "x_exact": x_exact,
            "metrics": metrics,
            "energies": energies,
            "dt_ms": dt_ms,
        }
        summary_rows.append(
            {
                "Langkah_h": h,
                "Jumlah_Iterasi": len(sim["t"]) - 1,
                "Simpangan_Maks_m": max_amp,
                "RMSE_m": metrics["rmse"],
                "MAE_m": metrics["mae"],
                "Galat_Maks_m": metrics["max_error"],
                "Galat_Akhir_m": metrics["final_error"],
                "Energi_Awal_J": energies[0],
                "Energi_Akhir_J": energies[-1],
                "Waktu_Komputasi_ms": dt_ms,
            }
        )
        print(
            f"{h:10.5f} | {len(sim['t'])-1:8d} | {max_amp:14.4f} | "
            f"{metrics['rmse']:12.3e} | {metrics['final_error']:12.3e} | {dt_ms:10.2f}"
        )

    pd.DataFrame(summary_rows).to_csv(
        OUT_DIR / "LAPORAN - (Euler Method) Simulasi Gerak Pegas.csv", index=False
    )
    return results


def save_visualizations(results: Dict[float, Dict[str, object]]) -> None:
    """Menyimpan 4 grafik terpisah (1 grafik = 1 PNG, 200 DPI) ke folder visualisasi."""
    plt.rcParams.update({"font.size": 10.5})

    # 1. Grafik h = 0.1 (memperlihatkan ketidakstabilan amplifikasi amplitudo)
    r_01 = results[0.1]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(r_01["t"], r_01["x"], color="#d62728", linewidth=2.0, label="Euler Eksplisit (h = 0.1)")
    ax.set_title("Simulasi Gerak Pegas dengan Metode Euler (h = 0.1 — Tidak Stabil)", fontweight="bold")
    ax.set_xlabel("Waktu t (detik)")
    ax.set_ylabel("Simpangan x (meter)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Gerak Pegas Langkah h 0.1.png", dpi=200)
    plt.close(fig)

    # 2. Grafik h = 0.001
    r_001 = results[0.001]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(r_001["t"], r_001["x"], color="#1f77b4", linewidth=1.8, label="Euler Eksplisit (h = 0.001)")
    ax.set_title("Simulasi Gerak Pegas dengan Metode Euler (h = 0.001)", fontweight="bold")
    ax.set_xlabel("Waktu t (detik)")
    ax.set_ylabel("Simpangan x (meter)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Gerak Pegas Langkah h 0.001.png", dpi=200)
    plt.close(fig)

    # 3. Grafik h = 0.00001 (subsampling ringan hanya untuk rendering kurva halus)
    r_00001 = results[0.00001]
    step_plot = max(1, len(r_00001["t"]) // 4000)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(r_00001["t"][::step_plot], r_00001["x"][::step_plot], color="#2ca02c", linewidth=1.8, label="Euler Eksplisit (h = 0.00001)")
    ax.set_title("Simulasi Gerak Pegas dengan Metode Euler (h = 0.00001)", fontweight="bold")
    ax.set_xlabel("Waktu t (detik)")
    ax.set_ylabel("Simpangan x (meter)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Gerak Pegas Langkah h 0.00001.png", dpi=200)
    plt.close(fig)

    # 4. Perbandingan langsung h = 0.001 & h = 0.00001 melawan solusi analitik eksak (zoom 2 periode terakhir)
    t_arr = np.asarray(r_001["t"])
    x_001 = np.asarray(r_001["x"])
    x_ex = np.asarray(r_001["x_exact"])
    mask_001 = t_arr >= 4.5

    t_fine = np.asarray(r_00001["t"][::step_plot])
    x_fine = np.asarray(r_00001["x"][::step_plot])
    mask_fine = t_fine >= 4.5

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_arr[mask_001], x_ex[mask_001], "k-", linewidth=2.4, label="Solusi Eksak 0.2 cos(10t)")
    ax.plot(t_arr[mask_001], x_001[mask_001], "--", color="#1f77b4", linewidth=2.0, label="Euler h = 0.001 (amplitudo sedikit tumbuh)")
    ax.plot(t_fine[mask_fine], x_fine[mask_fine], ":", color="#2ca02c", linewidth=2.2, label="Euler h = 0.00001 (hampir berimpit eksak)")
    ax.set_title("Perbandingan Detail Euler Eksplisit vs Solusi Eksak (t = 4.5 s.d. 2pi)", fontweight="bold")
    ax.set_xlabel("Waktu t (detik)")
    ax.set_ylabel("Simpangan x (meter)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Perbandingan Euler vs Solusi Eksak.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Titik masuk utama simulasi gerak pegas dengan Metode Euler."""
    results = run_spring_simulations()
    save_visualizations(results)
    print(f"\nLaporan CSV tersimpan di: {OUT_DIR}")
    print(f"Visualisasi PNG tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
