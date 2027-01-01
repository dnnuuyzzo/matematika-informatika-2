"""Eksperimen Matematis Mandiri: Orde Konvergensi, Energi Mekanik, dan PDB Eksponensial.

Membuktikan karakteristik matematis utama Metode Euler secara langsung:
1. Pembuktian orde konvergensi global O(h) (p ≈ 1) pada sistem gerak pegas.
2. Analisis pertumbuhan energi mekanik E(t) pada Euler Eksplisit dibandingkan
   kestabilan energi pada Euler Semi-Implisit (Symplectic).
3. Verifikasi Metode Euler 1D pada model pertumbuhan eksponensial dP/dt = 0.2*P,
   P(0) = 100 dengan variasi ukuran langkah h.

RUMUS MATEMATIS:
- Galat Global Metode Euler: E(h) = O(h^1)  ==>  log(E) ≈ 1 * log(h) + C
- Faktor Pertumbuhan Energi Euler Eksplisit per Langkah:
    E_{i+1} = (1 + omega^2 * h^2) * E_i
- Pertumbuhan Eksponensial 1D:
    dP/dt = r * P,   P(0) = P_0   ==>   P_eksak(t) = P_0 * exp(r * t)
"""

from __future__ import annotations

import importlib
import math
import sys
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


def experiment_convergence_order() -> List[Dict[str, object]]:
    """Skenario 1: Mengukur orde konvergensi empiris Metode Euler pada gerak pegas."""
    hs = [0.02, 0.01, 0.005, 0.0025, 0.00125]
    rmses_exp: List[float] = []
    rmses_sym: List[float] = []
    rows: List[Dict[str, object]] = []

    print("=== EKSPERIMEN 1: ORDE KONVERGENSI GERAK PEGAS (t = 0..2 detik) ===")
    for h in hs:
        res_e = euler.solve_spring_euler(k=10.0, m=0.1, x0=0.2, v0=0.0, t0=0.0, t_max=2.0, h=h)
        res_s = euler.solve_spring_symplectic(k=10.0, m=0.1, x0=0.2, v0=0.0, t0=0.0, t_max=2.0, h=h)
        x_ex, _ = euler.spring_exact_solution(res_e["t"], k=10.0, m=0.1, x0=0.2, v0=0.0)
        rmse_e = euler.compute_error_metrics(x_ex, res_e["x"])["rmse"]
        rmse_s = euler.compute_error_metrics(x_ex, res_s["x"])["rmse"]
        rmses_exp.append(rmse_e)
        rmses_sym.append(rmse_s)
        print(f"  h = {h:7.5f} | RMSE Explicit = {rmse_e:.5e} m | RMSE Symplectic = {rmse_s:.5e} m")
        rows.append({"Skenario": "Konvergensi_Pegas", "Langkah_h": h, "RMSE_Explicit": rmse_e, "RMSE_Symplectic": rmse_s})

    p_exp = euler.estimate_convergence_order(hs, rmses_exp)
    p_sym = euler.estimate_convergence_order(hs, rmses_sym)
    print(f"  Orde empiris -> Euler Eksplisit p ≈ {p_exp:.2f} | Euler Symplectic p ≈ {p_sym:.2f}\n")

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.loglog(hs, rmses_exp, "o-", color="#d62728", linewidth=2.2, label=f"Euler Eksplisit (p ≈ {p_exp:.2f})")
    ax.loglog(hs, rmses_sym, "s--", color="#1f77b4", linewidth=2.2, label=f"Euler Symplectic (p ≈ {p_sym:.2f})")
    ax.set_title("Konvergensi RMSE Gerak Pegas terhadap Ukuran Langkah Waktu h", fontweight="bold")
    ax.set_xlabel("Ukuran Langkah Waktu h (Skala Log)")
    ax.set_ylabel("RMSE Simpangan (Skala Log)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Eksperimen Orde Konvergensi Pegas.png", dpi=200)
    plt.close(fig)
    return rows


def experiment_energy_conservation() -> None:
    """Skenario 2: Membandingkan energi mekanik Euler Eksplisit vs Symplectic (h = 0.01)."""
    h = 0.01
    t_max = 2.0 * math.pi
    res_e = euler.solve_spring_euler(k=10.0, m=0.1, x0=0.2, v0=0.0, t0=0.0, t_max=t_max, h=h)
    res_s = euler.solve_spring_symplectic(k=10.0, m=0.1, x0=0.2, v0=0.0, t0=0.0, t_max=t_max, h=h)

    e_exp = euler.spring_mechanical_energy(res_e["x"], res_e["v"], k=10.0, m=0.1)
    e_sym = euler.spring_mechanical_energy(res_s["x"], res_s["v"], k=10.0, m=0.1)
    e_exact = 0.5 * 10.0 * (0.2 ** 2)

    print("=== EKSPERIMEN 2: DRIFT ENERGI MEKANIK GERAK PEGAS (h = 0.01) ===")
    print(f"  Energi awal eksak        : {e_exact:.4f} J")
    print(f"  Energi akhir Eksplisit   : {e_exp[-1]:.4f} J (naik {(e_exp[-1]/e_exact - 1)*100:.1f}%)")
    print(f"  Energi akhir Symplectic  : {e_sym[-1]:.4f} J (selisih {abs(e_sym[-1]-e_exact)/e_exact*100:.2f}%)\n")

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.axhline(e_exact, color="black", linestyle="--", linewidth=1.8, label=f"Energi Eksak Konstan ({e_exact:.2f} J)")
    ax.plot(res_e["t"], e_exp, color="#d62728", linewidth=2.2, label="Euler Eksplisit (Energi Tumbuh)")
    ax.plot(res_s["t"], e_sym, color="#2ca02c", linewidth=2.2, label="Euler Symplectic (Energi Terjaga)")
    ax.set_title("Perbandingan Energi Mekanik Total Gerak Pegas (h = 0.01)", fontweight="bold")
    ax.set_xlabel("Waktu t (detik)")
    ax.set_ylabel("Energi Mekanik Total E(t) (Joule)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Eksperimen Energi Mekanik Pegas.png", dpi=200)
    plt.close(fig)


def experiment_exponential_growth() -> None:
    """Skenario 3: Simulasi PDB pertumbuhan populasi dP/dt = 0.2*P, P(0) = 100."""
    f_pop = lambda t, p: 0.2 * p
    exact_pop = lambda t: 100.0 * math.exp(0.2 * t)
    hs = [1.0, 0.5, 0.1]

    print("=== EKSPERIMEN 3: PERTUMBUHAN EKSPONENSIAL dP/dt = 0.2*P, P(0) = 100 ===")
    t_fine = np.linspace(0.0, 10.0, 200)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_fine, 100.0 * np.exp(0.2 * t_fine), "k-", linewidth=2.4, label="Solusi Eksak 100 exp(0.2t)")

    colors = ["#d62728", "#dd6b20", "#1f77b4"]
    for h, col in zip(hs, colors):
        ts, ps = euler.solve_ode_euler(f_pop, 0.0, 100.0, 10.0, h, method="explicit")
        m = euler.compute_error_metrics([exact_pop(t) for t in ts], ps)
        print(f"  h = {h:3.1f} | P(10) Euler = {ps[-1]:7.2f} | Eksak = {exact_pop(10.0):7.2f} | RMSE = {m['rmse']:6.2f}")
        ax.plot(ts, ps, "--", color=col, linewidth=1.9, label=f"Euler h = {h} (RMSE = {m['rmse']:.2f})")

    ax.set_title("Simulasi Pertumbuhan Eksponensial dP/dt = 0.2P dengan Variasi Langkah h", fontweight="bold")
    ax.set_xlabel("Waktu t")
    ax.set_ylabel("Populasi P(t)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Eksperimen Pertumbuhan Eksponensial.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Titik masuk utama seluruh eksperimen matematis mandiri Metode Euler."""
    rows = experiment_convergence_order()
    experiment_energy_conservation()
    experiment_exponential_growth()
    pd.DataFrame(rows).to_csv(
        OUT_DIR / "LAPORAN - (Euler Method) Eksperimen Matematis Mandiri.csv", index=False
    )
    print(f"\nLaporan & grafik eksperimen tersimpan di: {OUT_DIR} dan {VIS_DIR}")


if __name__ == "__main__":
    main()
