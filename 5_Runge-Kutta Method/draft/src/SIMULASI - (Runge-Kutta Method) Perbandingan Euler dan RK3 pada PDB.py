import importlib
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

rk = importlib.import_module("LIBRARY - (Runge-Kutta Method) Math Library")


def simulasi_eksponensial() -> None:
    print("SIMULASI 1: PERTUMBUHAN EKSPONENSIAL dy/dx = y, y(0) = 1")
    f_exp = lambda x, y: y
    res_e = rk.solve_ode(f_exp, 0.0, 1.0, 1.0, 0.25, rk.euler_step, "Euler")
    res_r = rk.solve_ode(f_exp, 0.0, 1.0, 1.0, 0.25, rk.rk3_classical_step, "RK3")
    exact_1 = math.e
    print(f"  Eksak e^1 = {exact_1:.6f} | Euler = {res_e.ys[-1]:.6f} | RK3 = {res_r.ys[-1]:.6f}")

    x_fine = np.linspace(0.0, 1.0, 200)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x_fine, np.exp(x_fine), "k-", linewidth=2.2, label="Solusi Eksak exp(x)")
    ax.plot(res_r.xs, res_r.ys, "o--", color="#1f77b4", label="RK3 Klasik (h=0.25)")
    ax.plot(res_e.xs, res_e.ys, "s:", color="#d62728", label="Euler (h=0.25)")
    ax.set_title("Perbandingan Metode Euler vs RK3 pada PDB Eksponensial", fontweight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y(x)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Runge-Kutta Method) Simulasi Solusi Eksponensial.png", dpi=160)
    plt.close(fig)


def simulasi_polinomial_orde3() -> None:
    print("\nSIMULASI 2: POLINOMIAL DERAJAT TIGA dy/dx = -2x^3 + 12x^2 - 20x + 8.5")
    poly = rk.get_benchmark_problems()[0]
    h = 0.5
    res_e = rk.solve_ode(poly.f, poly.x0, poly.y0, poly.x_end, h, rk.euler_step, "Euler")
    res_r = rk.solve_ode(poly.f, poly.x0, poly.y0, poly.x_end, h, rk.rk3_classical_step, "RK3")
    y_exact = poly.exact(res_r.xs)

    print(f"{'x':>6} | {'Eksak':>10} | {'Euler':>10} | {'RK3':>10} | {'Err RK3':>10}")
    print("-" * 58)
    for x, ye, yr, yex in zip(res_r.xs, res_e.ys, res_r.ys, y_exact):
        print(f"{x:6.2f} | {yex:10.4f} | {ye:10.4f} | {yr:10.4f} | {abs(yr - yex):10.2e}")

    print("\nEksperimen Ukuran Langkah h:")
    for h_step in [0.5, 0.25, 0.1, 0.05]:
        me = rk.compute_metrics(rk.solve_ode(poly.f, poly.x0, poly.y0, poly.x_end, h_step, rk.euler_step, "Euler"), poly)
        mr = rk.compute_metrics(rk.solve_ode(poly.f, poly.x0, poly.y0, poly.x_end, h_step, rk.rk3_classical_step, "RK3"), poly)
        print(f"  h={h_step:5.2f} | Euler RMSE={me['rmse']:.6f} | RK3 RMSE={mr['rmse']:.2e}")

    x_fine = np.linspace(0.0, 1.0, 200)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(x_fine, poly.exact(x_fine), "k-", linewidth=2.2, label="Solusi Eksak")
    ax.plot(res_r.xs, res_r.ys, "o--", color="#1f77b4", markersize=7, label="RK3 Klasik (h=0.5)")
    ax.plot(res_e.xs, res_e.ys, "s:", color="#d62728", markersize=7, label="Euler (h=0.5)")
    ax.set_title("Perbandingan Euler vs RK3 terhadap Solusi Eksak (Kasus Polinomial)", fontweight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y(x)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Runge-Kutta Method) Simulasi Solusi Euler vs RK3 Polinomial.png", dpi=160)
    plt.close(fig)


def main() -> None:
    simulasi_eksponensial()
    simulasi_polinomial_orde3()
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
