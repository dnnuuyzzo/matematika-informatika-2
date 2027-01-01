"""
Simulasi Metode Euler pada PDB Peluruhan Eksponensial dan Osilator Harmonik.

Skrip ini mendemonstrasikan dua fenomena utama Metode Euler menggunakan pustaka
matematika mandiri di folder lib/:
1. Peluruhan Eksponensial (PDB Skalar Linear):
   dy/dx = -1.5 * y,  y(0) = 1,  solusi eksak y(x) = exp(-1.5 * x)
   Membandingkan Euler Eksplisit (under-estimate), Euler Implisit (over-estimate),
   serta pembanding ringan Euler Termodifikasi.
2. Osilator Harmonik Sederhana (Sistem PDB Vektor 2D):
   y'' + y = 0  <=>  q' = p,  p' = -q,   q(0) = 1, p(0) = 0
   Solusi eksak: q(t) = cos(t), p(t) = -sin(t), energi mekanik E(t) = 0.5*(q^2 + p^2) = 0.5.
   Menampilkan pertumbuhan amplitudo & drift energi pada Euler Eksplisit
   (E_{n+1} = (1 + h^2) * E_n) melawan kestabilan energi Euler Semi-Implisit (Symplectic).

RUMUS MATEMATIS INTI:
- Forward Euler    : y_{n+1} = y_n + h * f(x_n, y_n)
- Backward Euler   : y_{n+1} = y_n + h * f(x_{n+1}, y_{n+1})  (Newton-Raphson)
- Symplectic Euler : p_{n+1} = p_n - h * q_n,   q_{n+1} = q_n + h * p_{n+1}
- Energi Mekanik   : E(t) = 0.5 * (q(t)^2 + p(t)^2)
"""

import importlib
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

euler = importlib.import_module("LIBRARY - (Euler Method) Math Library")
plt.style.use("seaborn-v0_8-whitegrid")


def simulasi_peluruhan_eksponensial() -> None:
    """
    Simulasi 1: Menyelesaikan dy/dx = -1.5y, y(0) = 1 pada [0, 3] dengan h = 0.25
    dan membandingkan Explicit Euler, Backward Euler, serta pembanding Modified Euler.
    """
    print("=" * 74)
    print("SIMULASI 1: PELURUHAN EKSPONENSIAL dy/dx = -1.5*y, y(0) = 1 (h = 0.25)")
    print("=" * 74)
    f = lambda x, y: -1.5 * y
    exact = lambda x: math.exp(-1.5 * x)
    h = 0.25

    xs_exp, ys_exp = euler.solve_ode_euler(f, 0.0, 1.0, 3.0, h, method="explicit")
    xs_bck, ys_bck = euler.solve_ode_euler(f, 0.0, 1.0, 3.0, h, method="backward")
    xs_mod, ys_mod = euler.solve_ode_euler(f, 0.0, 1.0, 3.0, h, method="modified")

    for name, xs, ys in [
        ("Explicit Euler", xs_exp, ys_exp),
        ("Backward Euler", xs_bck, ys_bck),
        ("Modified (Pembanding)", xs_mod, ys_mod),
    ]:
        m = euler.compute_error_metrics([exact(x) for x in xs], ys)
        print(f"  {name:<22} | MAE={m['mae']:.6f} | RMSE={m['rmse']:.6f} | MaxErr={m['max_error']:.6f}")

    # Visualisasi 1 (Terpisah): Peluruhan Eksponensial
    x_fine = np.linspace(0.0, 3.0, 300)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(x_fine, np.exp(-1.5 * x_fine), color="#111111", linewidth=2.3, label="Solusi Eksak exp(-1.5x)")
    ax.plot(xs_exp, ys_exp, "o--", color="#d62728", linewidth=1.9, markersize=5, label=f"Explicit Euler (h={h})")
    ax.plot(xs_bck, ys_bck, "^:", color="#2ca02c", linewidth=2.0, markersize=5.5, label=f"Backward Euler (h={h})")
    ax.plot(xs_mod, ys_mod, "s-", color="#1f77b4", linewidth=1.8, markersize=4.5, label=f"Modified Euler / Pembanding (h={h})")
    ax.set_title("Simulasi Peluruhan Eksponensial: Explicit vs Backward Euler (h = 0.25)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y(x)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Simulasi Peluruhan Eksponensial.png", dpi=200)
    plt.close(fig)


def simulasi_osilator_harmonik() -> None:
    """
    Simulasi 2: Menyelesaikan sistem osilator harmonik y'' + y = 0 (q' = p, p' = -q)
    pada [0, 12] dengan h = 0.1, lalu memvisualisasikan posisi q(t) dan drift energi E(t)
    pada dua grafik PNG terpisah.
    """
    print("\n" + "=" * 74)
    print("SIMULASI 2: OSILATOR HARMONIK y'' + y = 0  (q' = p, p' = -q; h = 0.1)")
    print("=" * 74)
    f_sys = lambda t, s: [s[1], -s[0]]
    h = 0.1
    t_end = 12.0

    # Integrasi Explicit Euler dan Symplectic (Semi-Implicit) Euler dari pustaka lib/
    ts_e, states_e = euler.solve_system_euler(f_sys, 0.0, [1.0, 0.0], t_end, h, modified=False)
    ts_s, states_s = euler.solve_symplectic_euler(
        f_pos=lambda t, p: p, f_vel=lambda t, q: -q, t0=0.0, q0=1.0, p0=0.0, t_end=t_end, h=h
    )
    ts_m, states_m = euler.solve_system_euler(f_sys, 0.0, [1.0, 0.0], t_end, h, modified=True)

    q_exp = [s[0] for s in states_e]
    q_sym = [s[0] for s in states_s]
    q_mod = [s[0] for s in states_m]

    # Rumus energi mekanik total: E(t) = 0.5 * (q^2 + p^2) (nilai eksak konstan = 0.5)
    e_exp = [0.5 * (s[0] ** 2 + s[1] ** 2) for s in states_e]
    e_sym = [0.5 * (s[0] ** 2 + s[1] ** 2) for s in states_s]
    e_mod = [0.5 * (s[0] ** 2 + s[1] ** 2) for s in states_m]

    print(f"  Posisi akhir t={t_end:.1f}  | Eksak={math.cos(t_end):+.4f} | Explicit={q_exp[-1]:+.4f} | Symplectic={q_sym[-1]:+.4f} | Modified={q_mod[-1]:+.4f}")
    print(f"  Energi akhir E({t_end:.1f}) | Eksak=0.5000 | Explicit={e_exp[-1]:.4f} (Drift +{(e_exp[-1]/0.5 - 1)*100:.1f}%) | Symplectic={e_sym[-1]:.4f} | Modified={e_mod[-1]:.4f}")

    # Visualisasi 2A (Terpisah): Posisi Osilator Harmonik q(t)
    t_fine = np.linspace(0.0, t_end, 400)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_fine, np.cos(t_fine), color="#111111", linewidth=2.2, label="Solusi Eksak cos(t)")
    ax.plot(ts_e, q_exp, "--", color="#d62728", linewidth=1.9, label="Explicit Euler (Amplitudo Tumbuh)")
    ax.plot(ts_s, q_sym, "-", color="#2ca02c", linewidth=1.9, label="Symplectic Euler (Amplitudo Terjaga)")
    ax.plot(ts_m, q_mod, ":", color="#1f77b4", linewidth=2.0, label="Modified Euler (Pembanding Orde 2)")
    ax.set_title("Simulasi Posisi Osilator Harmonik y'' + y = 0 (h = 0.1)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Waktu (t)", fontsize=11)
    ax.set_ylabel("Posisi q(t)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.3, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Simulasi Osilator Harmonik.png", dpi=200)
    plt.close(fig)

    # Visualisasi 2B (Terpisah): Drift Energi Mekanik E(t) = 0.5*(q^2 + p^2)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.axhline(0.5, color="#111111", linestyle="-", linewidth=2.2, label="Energi Eksak E(t) = 0.50 (Konstan)")
    ax.plot(ts_e, e_exp, "--", color="#d62728", linewidth=2.2, label=r"Explicit Euler ($E_n = (1 + h^2)^n E_0$ -> Drift)")
    ax.plot(ts_s, e_sym, "-", color="#2ca02c", linewidth=2.0, label="Symplectic Euler (Terbatas di Sekitar 0.50)")
    ax.plot(ts_m, e_mod, ":", color="#1f77b4", linewidth=2.0, label="Modified Euler (Pembanding Orde 2)")
    ax.set_title("Evolusi Energi Mekanik Osilator Harmonik E(t) = 0.5(q^2 + p^2)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Waktu (t)", fontsize=11)
    ax.set_ylabel("Energi Mekanik Total E(t)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.4, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Euler Method) Simulasi Energi Osilator Harmonik.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Menjalankan kedua simulasi Metode Euler dan menyimpan seluruh grafik terpisah."""
    simulasi_peluruhan_eksponensial()
    simulasi_osilator_harmonik()
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
