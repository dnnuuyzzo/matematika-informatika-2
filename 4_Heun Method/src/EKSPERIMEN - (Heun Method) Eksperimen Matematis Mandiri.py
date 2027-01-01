"""
Eksperimen Matematis Mandiri: Analisis Sifat Numerik Metode Heun (RK2).

Skrip ini menjalankan tiga skenario eksperimen matematis independen menggunakan
library mandiri Metode Heun:
1. Skenario 1: Pembuktian orde konvergensi global O(h^2) Metode Heun (p ~= 2.0)
   dibandingkan Metode Euler Eksplisit (p ~= 1.0) untuk h in {0.2, 0.1, 0.05, 0.025, 0.0125}.
2. Skenario 2: Perbandingan ketiga rezim redaman fisis osilator harmonik
   (underdamped, critically damped, overdamped) melawan solusi analitik eksak.
3. Skenario 3: Analisis pengaruh iterasi korektor (Euler vs Heun 1-korektor vs
   Heun iteratif) serta studi peluruhan energi mekanik pada osilator non-linear
   Duffing (m*x'' + b*x' + k*x + beta*x^3 = 0).

RUMUS MATEMATIS:
- Orde konvergensi empiris:
      E(h) ~= C * h^p   =>   p = ln(E(h_1) / E(h_2)) / ln(h_1 / h_2)
- Klasifikasi redaman berdasarkan diskriminan karakteristik:
      Delta = b^2 - 4*m*k   (Delta < 0 underdamped, Delta = 0 critical, Delta > 0 overdamped)
- Osilator non-linear Duffing teredam dan energi mekanik totalnya:
      m*x'' + b*x' + k*x + beta*x^3 = 0
      E(t) = (1/2)*m*v^2 + (1/2)*k*x^2 + (1/4)*beta*x^4
      dE/dt = -b * v^2 <= 0   (energi meluruh monoton untuk b > 0)
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

heun = importlib.import_module("LIBRARY - (Heun Method) Math Library")


def skenario_1_orde_konvergensi() -> Path:
    """Membuktikan secara empiris orde konvergensi O(h^2) Heun vs O(h) Euler."""
    print("\n" + "=" * 78)
    print("SKENARIO 1: PEMBUKTIAN ORDE KONVERGENSI GLOBAL HEUN O(h^2) vs EULER O(h)")
    print("=" * 78)

    # Uji pada PDB skalar y' = -1.5y, y(0) = 1, t in [0, 2], eksak y(2) = exp(-3)
    f = lambda t, y: -1.5 * y
    y_exact = math.exp(-3.0)
    hs = [0.2, 0.1, 0.05, 0.025, 0.0125]
    errs_euler = []
    errs_heun = []

    print(f"{'h':>10} | {'Galat Euler':>14} | {'Galat Heun':>14} | {'Rasio Euler/Heun':>16}")
    print("-" * 64)
    for h in hs:
        _, ye = heun.solve_ode_euler(f, 0.0, 1.0, 2.0, h)
        _, yh = heun.solve_ode_heun(f, 0.0, 1.0, 2.0, h)
        ee = abs(ye[-1] - y_exact)
        eh = abs(yh[-1] - y_exact)
        errs_euler.append(ee)
        errs_heun.append(eh)
        print(f"{h:10.4f} | {ee:14.6e} | {eh:14.6e} | {ee / eh:16.2f}x")

    ord_euler = heun.estimate_convergence_order(hs, errs_euler)
    ord_heun = heun.estimate_convergence_order(hs, errs_heun)
    print(f"\nSlope log-log Euler : p = {ord_euler['loglog_slope']:.4f} (teori = 1.00)")
    print(f"Slope log-log Heun  : p = {ord_heun['loglog_slope']:.4f} (teori = 2.00)")

    # Visualisasi log-log galat vs ukuran langkah h
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.loglog(
        hs,
        errs_euler,
        "o-",
        color="#C0392B",
        linewidth=2.0,
        markersize=7,
        label=f"Euler Eksplisit (p = {ord_euler['loglog_slope']:.2f})",
    )
    ax.loglog(
        hs,
        errs_heun,
        "s-",
        color="#1F618D",
        linewidth=2.0,
        markersize=7,
        label=f"Metode Heun RK2 (p = {ord_heun['loglog_slope']:.2f})",
    )

    # Garis acuan kemiringan teoretis O(h) dan O(h^2)
    h_arr = np.array(hs)
    ref_o1 = errs_euler[-1] * (h_arr / h_arr[-1]) ** 1
    ref_o2 = errs_heun[-1] * (h_arr / h_arr[-1]) ** 2
    ax.loglog(h_arr, ref_o1, ":", color="#C0392B", alpha=0.6, label="Garis Acuan O(h)")
    ax.loglog(h_arr, ref_o2, ":", color="#1F618D", alpha=0.6, label="Garis Acuan O(h^2)")

    ax.set_title(
        "Analisis Orde Konvergensi Global: Metode Heun O(h^2) vs Euler O(h)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Ukuran Langkah h (skala log)", fontsize=10.5)
    ax.set_ylabel("Galat Global |y_eksak(2) - y_numerik(2)| (skala log)", fontsize=10.5)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    fig.tight_layout()
    out_path = VIS_DIR / "VISUALISASI - (Heun Method) Orde Konvergensi Heun vs Euler.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def skenario_2_tiga_rezim_redaman() -> Path:
    """Membandingkan tiga rezim redaman osilator harmonik terhadap solusi analitik eksak."""
    print("\n" + "=" * 78)
    print("SKENARIO 2: PERBANDINGAN TIGA REZIM REDAMAN FISIS (HEUN vs EKSAK)")
    print("=" * 78)

    m, k = 1.5, 26.8
    b_crit = 2.0 * math.sqrt(m * k)  # b_c = 2*sqrt(m*k) ~= 12.6807 Ns/m
    x0, v0 = 1.0, 0.0
    t_end, h = 5.0, 0.02

    configs = [
        ("Underdamped (b = 0.90 Ns/m)", 0.9, "#1F618D"),
        (f"Critically Damped (b = {b_crit:.2f} Ns/m)", b_crit, "#27AE60"),
        ("Overdamped (b = 24.00 Ns/m)", 24.0, "#8E44AD"),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    print(f"{'Rezim Redaman':<36} | {'Delta':>10} | {'RMSE (m)':>12} | {'MaxAbsErr (m)':>14}")
    print("-" * 80)

    for label, b_val, color in configs:
        regime, disc = heun.classify_damping_regime(m, k, b_val)
        f_sys = lambda t, s, bv=b_val: heun.damped_oscillator_ode(t, s, m, k, bv)
        ts, states = heun.solve_system_heun(f_sys, 0.0, [x0, v0], t_end, h)
        xs_num = [s[0] for s in states]
        xs_ex = [heun.exact_damped_oscillator(t, x0, v0, m, k, b_val)[0] for t in ts]
        met = heun.compute_error_metrics(xs_ex, xs_num)
        print(
            f"{label:<36} | {disc:10.3f} | {met['rmse']:12.6e} | {met['max_abs_error']:14.6e}"
        )

        # Plot garis eksak (solid tipis) dan titik/garis Heun (dashed)
        ax.plot(ts, xs_ex, color=color, linewidth=2.2, alpha=0.85, label=f"Eksak: {label}")
        ax.plot(
            ts[::6],
            xs_num[::6],
            "o",
            color=color,
            markersize=4.0,
            markerfacecolor="white",
            markeredgewidth=1.2,
            label=f"Heun: {regime}",
        )

    ax.axhline(0.0, color="#555555", linewidth=0.9, alpha=0.6)
    ax.set_title(
        "Perbandingan Tiga Rezim Redaman Osilator Harmonik: Heun (h=0.02 s) vs Eksak",
        fontsize=11.8,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Waktu t (s)", fontsize=10.5)
    ax.set_ylabel("Simpangan x(t) (m)", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(loc="upper right", frameon=True, fontsize=8.3, ncol=2)
    fig.tight_layout()
    out_path = VIS_DIR / "VISUALISASI - (Heun Method) Perbandingan Tiga Rezim Redaman.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def skenario_3_iterasi_korektor_dan_duffing() -> tuple[Path, Path]:
    """Menguji efek iterasi korektor dan melacak energi osilator non-linear Duffing."""
    print("\n" + "=" * 78)
    print("SKENARIO 3: ITERASI KOREKTOR & PELURUHAN ENERGI OSILATOR DUFFING NON-LINEAR")
    print("=" * 78)

    # Bagian 3A: Euler vs Heun 1-Korektor vs Heun Iteratif pada h = 0.07 s
    m, k, b = 1.5, 26.8, 0.9
    x0, v0 = 0.56, 10.0
    t_end, h_test = 6.0, 0.07
    f_lin = lambda t, s: heun.damped_oscillator_ode(t, s, m, k, b)

    ts_e, st_e = heun.solve_system_euler(f_lin, 0.0, [x0, v0], t_end, h_test)
    ts_h, st_h = heun.solve_system_heun(f_lin, 0.0, [x0, v0], t_end, h_test)
    ts_it, st_it, iters = heun.solve_system_heun_iterative(
        f_lin, 0.0, [x0, v0], t_end, h_test, tol=1e-10
    )

    x_ex = [heun.exact_damped_oscillator(t, x0, v0, m, k, b)[0] for t in ts_h]
    met_e = heun.compute_error_metrics(x_ex, [s[0] for s in st_e])
    met_h = heun.compute_error_metrics(x_ex, [s[0] for s in st_h])
    met_it = heun.compute_error_metrics(x_ex, [s[0] for s in st_it])

    print(f"Perbandingan Korektor pada Osilator Linear (h = {h_test} s, t in [0, {t_end}] s):")
    print(f"  Euler Eksplisit : RMSE = {met_e['rmse']:.6f} m | MaxAbsErr = {met_e['max_abs_error']:.6f} m")
    print(f"  Heun 1-Korektor : RMSE = {met_h['rmse']:.6f} m | MaxAbsErr = {met_h['max_abs_error']:.6f} m")
    print(
        f"  Heun Iteratif   : RMSE = {met_it['rmse']:.6f} m | MaxAbsErr = {met_it['max_abs_error']:.6f} m "
        f"(rata-rata {sum(iters)/len(iters):.2f} iter/langkah)"
    )

    fig_a, ax_a = plt.subplots(figsize=(8.8, 5.2))
    t_dense = np.linspace(0.0, t_end, 800)
    x_dense = [heun.exact_damped_oscillator(float(t), x0, v0, m, k, b)[0] for t in t_dense]
    ax_a.plot(t_dense, x_dense, color="#1B2631", linewidth=2.2, label="Solusi Eksak")
    ax_a.plot(ts_e, [s[0] for s in st_e], ":", color="#C0392B", linewidth=1.7, label=f"Euler Eksplisit (RMSE={met_e['rmse']:.3f} m)")
    ax_a.plot(ts_h, [s[0] for s in st_h], "--", color="#D35400", linewidth=1.8, label=f"Heun 1-Korektor (RMSE={met_h['rmse']:.3f} m)")
    ax_a.plot(ts_it, [s[0] for s in st_it], "-.", color="#1F618D", linewidth=1.9, label=f"Heun Iteratif (RMSE={met_it['rmse']:.3f} m)")
    ax_a.set_title(
        f"Pengaruh Iterasi Korektor: Euler vs Heun 1-Korektor vs Heun Iteratif (h = {h_test} s)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_a.set_xlabel("Waktu t (s)", fontsize=10.5)
    ax_a.set_ylabel("Simpangan x(t) (m)", fontsize=10.5)
    ax_a.grid(True, linestyle=":", alpha=0.65)
    ax_a.legend(loc="upper right", frameon=True, fontsize=9.0)
    fig_a.tight_layout()
    p_a = (
        VIS_DIR
        / "VISUALISASI - (Heun Method) Perbandingan Euler vs Heun 1-Korektor vs Heun Iteratif.png"
    )
    fig_a.savefig(p_a, dpi=200)
    plt.close(fig_a)

    # Bagian 3B: Peluruhan Energi Mekanik pada Osilator Non-Linear Duffing
    # m*x'' + b*x' + k*x + beta*x^3 = 0
    beta = 12.0  # Kekakuan non-linear kubik (N/m^3)
    b_duf = 0.60
    x0_d, v0_d = 1.4, 0.0
    t_end_d, h_d = 10.0, 0.01
    f_duf = lambda t, s: heun.duffing_oscillator_ode(t, s, m, k, b_duf, beta)

    ts_de, st_de = heun.solve_system_euler(f_duf, 0.0, [x0_d, v0_d], t_end_d, h_d)
    ts_dh, st_dh = heun.solve_system_heun(f_duf, 0.0, [x0_d, v0_d], t_end_d, h_d)
    ts_di, st_di, it_duf = heun.solve_system_heun_iterative(
        f_duf, 0.0, [x0_d, v0_d], t_end_d, h_d, tol=1e-11
    )
    # Referensi langkah sangat halus (h = 0.001 s) untuk osilator non-linear
    ts_ref, st_ref = heun.solve_system_heun(f_duf, 0.0, [x0_d, v0_d], t_end_d, 0.001)

    e_de = [heun.mechanical_energy(s[0], s[1], m, k, beta=beta) for s in st_de]
    e_dh = [heun.mechanical_energy(s[0], s[1], m, k, beta=beta) for s in st_dh]
    e_di = [heun.mechanical_energy(s[0], s[1], m, k, beta=beta) for s in st_di]
    e_ref = [heun.mechanical_energy(s[0], s[1], m, k, beta=beta) for s in st_ref]

    print(f"\nOsilator Non-Linear Duffing (beta={beta} N/m^3, b={b_duf} Ns/m, h={h_d} s):")
    print(f"  Energi Awal E(0)         = {e_ref[0]:.4f} J")
    print(f"  Energi Akhir Referensi   = {e_ref[-1]:.4f} J")
    print(f"  Energi Akhir Euler       = {e_de[-1]:.4f} J (galat = {abs(e_de[-1] - e_ref[-1]):.4e} J)")
    print(f"  Energi Akhir Heun 1-Kor  = {e_dh[-1]:.4f} J (galat = {abs(e_dh[-1] - e_ref[-1]):.4e} J)")
    print(
        f"  Energi Akhir Heun Iter   = {e_di[-1]:.4f} J (galat = {abs(e_di[-1] - e_ref[-1]):.4e} J, "
        f"avg iter = {sum(it_duf)/len(it_duf):.2f})"
    )

    fig_b, ax_b = plt.subplots(figsize=(8.8, 5.2))
    ax_b.plot(ts_ref, e_ref, color="#1B2631", linewidth=2.2, label="Referensi Halus (h = 0.001 s)")
    ax_b.plot(ts_de, e_de, ":", color="#C0392B", linewidth=1.8, label=f"Euler Eksplisit (h = {h_d} s)")
    ax_b.plot(ts_dh, e_dh, "--", color="#D35400", linewidth=1.8, label=f"Heun 1-Korektor (h = {h_d} s)")
    ax_b.plot(ts_di, e_di, "-.", color="#27AE60", linewidth=1.8, label=f"Heun Iteratif (h = {h_d} s)")
    ax_b.set_title(
        "Peluruhan Energi Mekanik pada Osilator Non-Linear Duffing (m*x'' + b*x' + k*x + beta*x^3 = 0)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax_b.set_xlabel("Waktu t (s)", fontsize=10.5)
    ax_b.set_ylabel("Energi Mekanik Total E(t) (Joule)", fontsize=10.5)
    ax_b.grid(True, linestyle=":", alpha=0.65)
    ax_b.legend(loc="upper right", frameon=True, fontsize=9.2)
    fig_b.tight_layout()
    p_b = (
        VIS_DIR
        / "VISUALISASI - (Heun Method) Peluruhan Energi Osilator Duffing Non-Linear.png"
    )
    fig_b.savefig(p_b, dpi=200)
    plt.close(fig_b)

    return p_a, p_b


def main() -> None:
    """Menjalankan seluruh skenario eksperimen matematis Metode Heun."""
    p1 = skenario_1_orde_konvergensi()
    p2 = skenario_2_tiga_rezim_redaman()
    p3, p4 = skenario_3_iterasi_korektor_dan_duffing()

    print("\nSeluruh visualisasi eksperimen tersimpan:")
    for p in [p1, p2, p3, p4]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
