"""
Implementasi Metode Heun pada Sistem Osilator Harmonik Teredam.

Skrip ini mensimulasikan gerak sistem pegas-massa teredam ringan (underdamped)
menggunakan library matematis mandiri Metode Heun (Runge-Kutta Orde 2),
membandingkannya terhadap solusi analitik eksak, menyimpan laporan numerik
lengkap ke file CSV, serta menghasilkan tiga visualisasi terpisah:
1. Perbandingan simpangan Metode Heun terhadap solusi analitik eksak.
2. Evolusi galat absolut simpangan terhadap waktu.
3. Diagram fasa (simpangan x terhadap kecepatan v) yang memperlihatkan spiral peluruhan.

RUMUS MATEMATIS:
- Persamaan gerak osilator harmonik teredam:
      m * x''(t) + b * x'(t) + k * x(t) = 0
- Reduksi ke sistem PDB orde 1 dengan vektor keadaan y = [x, v]^T:
      dx/dt = v
      dv/dt = -(b / m) * v - (k / m) * x
- Langkah Metode Heun (Prediktor-Korektor):
      k_1 = f(t_n, y_n)
      y_pred = y_n + h * k_1
      k_2 = f(t_n + h, y_pred)
      y_{n+1} = y_n + (h / 2) * (k_1 + k_2)
- Solusi analitik eksak rezim underdamped (Delta = b^2 - 4*m*k < 0):
      gamma = b / (2*m),   omega_d = sqrt(k/m - gamma^2)
      x(t) = exp(-gamma * t) * (A * cos(omega_d * t) + B * sin(omega_d * t))
      A = x_0,   B = (v_0 + gamma * x_0) / omega_d
"""

from __future__ import annotations

import csv
import importlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

heun = importlib.import_module("LIBRARY - (Heun Method) Math Library")


@dataclass(frozen=True)
class OscillatorConfig:
    """Konfigurasi parameter fisis dan integrasi sistem pegas-massa teredam."""

    m: float = 5.0     # Massa beban dalam kg
    k: float = 26.8    # Konstanta kekakuan pegas dalam N/m
    b: float = 0.9     # Koefisien redaman viskos dalam Ns/m
    x0: float = 0.56   # Simpangan awal dalam m
    v0: float = 10.0   # Kecepatan awal dalam m/s
    t0: float = 0.0    # Waktu awal dalam s
    t_end: float = 20.0  # Waktu akhir simulasi dalam s
    h: float = 0.1     # Ukuran langkah integrasi utama dalam s


def run_simulation(cfg: OscillatorConfig) -> dict:
    """Menjalankan simulasi osilator teredam dengan Metode Heun dan solusi analitik eksak."""
    regime, disc = heun.classify_damping_regime(cfg.m, cfg.k, cfg.b)
    gamma = cfg.b / (2.0 * cfg.m)
    omega_0 = math.sqrt(cfg.k / cfg.m)
    omega_d = math.sqrt(max(0.0, omega_0 * omega_0 - gamma * gamma))

    f_sys = lambda t, s: heun.damped_oscillator_ode(t, s, cfg.m, cfg.k, cfg.b)
    ts, states_heun = heun.solve_system_heun(
        f_sys, cfg.t0, [cfg.x0, cfg.v0], cfg.t_end, cfg.h
    )
    # Solusi Heun langkah halus (h = 0.01 s) untuk menunjukkan efek penyusutan langkah
    ts_fine, states_fine = heun.solve_system_heun(
        f_sys, cfg.t0, [cfg.x0, cfg.v0], cfg.t_end, 0.01
    )

    x_heun = [s[0] for s in states_heun]
    v_heun = [s[1] for s in states_heun]
    exact_pairs = [
        heun.exact_damped_oscillator(t, cfg.x0, cfg.v0, cfg.m, cfg.k, cfg.b) for t in ts
    ]
    x_exact = [p[0] for p in exact_pairs]
    v_exact = [p[1] for p in exact_pairs]

    abs_err_x = [abs(xe - xh) for xe, xh in zip(x_exact, x_heun)]
    rel_err_x_pct = [
        ((xe - xh) / xe) * 100.0 if abs(xe) > 1e-12 else 0.0
        for xe, xh in zip(x_exact, x_heun)
    ]
    energy_heun = [
        heun.mechanical_energy(x, v, cfg.m, cfg.k) for x, v in zip(x_heun, v_heun)
    ]
    energy_exact = [
        heun.mechanical_energy(x, v, cfg.m, cfg.k) for x, v in zip(x_exact, v_exact)
    ]

    metrics_coarse = heun.compute_error_metrics(x_exact, x_heun)
    x_exact_fine = [
        heun.exact_damped_oscillator(t, cfg.x0, cfg.v0, cfg.m, cfg.k, cfg.b)[0]
        for t in ts_fine
    ]
    metrics_fine = heun.compute_error_metrics(
        x_exact_fine, [s[0] for s in states_fine]
    )

    return {
        "regime": regime,
        "discriminant": disc,
        "gamma": gamma,
        "omega_0": omega_0,
        "omega_d": omega_d,
        "ts": ts,
        "x_heun": x_heun,
        "v_heun": v_heun,
        "x_exact": x_exact,
        "v_exact": v_exact,
        "abs_err_x": abs_err_x,
        "rel_err_x_pct": rel_err_x_pct,
        "energy_heun": energy_heun,
        "energy_exact": energy_exact,
        "metrics_coarse": metrics_coarse,
        "metrics_fine": metrics_fine,
    }


def save_csv_report(data: dict, csv_path: Path) -> None:
    """Menyimpan seluruh titik hasil simulasi ke file CSV terstruktur."""
    headers = [
        "t_s",
        "x_heun_m",
        "v_heun_ms",
        "x_eksak_m",
        "v_eksak_ms",
        "galat_absolut_x_m",
        "galat_relatif_x_persen",
        "energi_heun_J",
        "energi_eksak_J",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for i in range(len(data["ts"])):
            writer.writerow(
                [
                    f"{data['ts'][i]:.4f}",
                    f"{data['x_heun'][i]:.8f}",
                    f"{data['v_heun'][i]:.8f}",
                    f"{data['x_exact'][i]:.8f}",
                    f"{data['v_exact'][i]:.8f}",
                    f"{data['abs_err_x'][i]:.8f}",
                    f"{data['rel_err_x_pct'][i]:.6f}",
                    f"{data['energy_heun'][i]:.8f}",
                    f"{data['energy_exact'][i]:.8f}",
                ]
            )


def generate_plots(cfg: OscillatorConfig, data: dict) -> List[Path]:
    """Menghasilkan tiga visualisasi terpisah (1 grafik per file PNG, >= 180 DPI)."""
    saved_paths: List[Path] = []
    t_dense = np.linspace(cfg.t0, cfg.t_end, 1200)
    exact_dense = [
        heun.exact_damped_oscillator(float(t), cfg.x0, cfg.v0, cfg.m, cfg.k, cfg.b)
        for t in t_dense
    ]
    x_dense = [p[0] for p in exact_dense]
    v_dense = [p[1] for p in exact_dense]

    # Grafik 1: Simpangan Osilator Heun vs Eksak
    fig1, ax1 = plt.subplots(figsize=(8.8, 5.2))
    ax1.plot(t_dense, x_dense, color="#1B365D", linewidth=2.1, label="Solusi Analitik Eksak")
    ax1.plot(
        data["ts"],
        data["x_heun"],
        linestyle="--",
        color="#C0392B",
        linewidth=1.8,
        label=f"Metode Heun (h = {cfg.h} s)",
    )
    ax1.axhline(0.0, color="#666666", linewidth=0.9, alpha=0.6)
    ax1.set_title(
        "Simpangan Osilator Harmonik Teredam: Metode Heun vs Solusi Eksak",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Waktu t (s)", fontsize=10.5)
    ax1.set_ylabel("Simpangan x(t) (m)", fontsize=10.5)
    ax1.grid(True, linestyle=":", alpha=0.65)
    ax1.legend(loc="upper right", frameon=True, fontsize=9.5)
    fig1.tight_layout()
    p1 = VIS_DIR / "VISUALISASI - (Heun Method) Simpangan Osilator Heun vs Eksak.png"
    fig1.savefig(p1, dpi=200)
    plt.close(fig1)
    saved_paths.append(p1)

    # Grafik 2: Galat Absolut Osilator terhadap Waktu
    fig2, ax2 = plt.subplots(figsize=(8.8, 5.2))
    ax2.plot(
        data["ts"],
        data["abs_err_x"],
        color="#D35400",
        linewidth=1.9,
        label=f"|x_eksak(t) - x_heun(t)| pada h = {cfg.h} s",
    )
    ax2.fill_between(data["ts"], data["abs_err_x"], color="#F39C12", alpha=0.18)
    ax2.set_title(
        "Evolusi Galat Absolut Simpangan Metode Heun terhadap Waktu",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Waktu t (s)", fontsize=10.5)
    ax2.set_ylabel("Galat Absolut |e_x(t)| (m)", fontsize=10.5)
    ax2.grid(True, linestyle=":", alpha=0.65)
    ax2.legend(loc="upper right", frameon=True, fontsize=9.5)
    fig2.tight_layout()
    p2 = VIS_DIR / "VISUALISASI - (Heun Method) Galat Absolut Osilator terhadap Waktu.png"
    fig2.savefig(p2, dpi=200)
    plt.close(fig2)
    saved_paths.append(p2)

    # Grafik 3: Diagram Fasa Osilator Teredam (x vs v)
    fig3, ax3 = plt.subplots(figsize=(8.8, 5.2))
    ax3.plot(x_dense, v_dense, color="#1B365D", linewidth=2.0, label="Lintasan Fasa Eksak")
    ax3.plot(
        data["x_heun"],
        data["v_heun"],
        linestyle="--",
        color="#C0392B",
        linewidth=1.5,
        label=f"Lintasan Fasa Heun (h = {cfg.h} s)",
    )
    ax3.scatter([cfg.x0], [cfg.v0], color="#27AE60", s=65, zorder=5, label="Keadaan Awal (x0, v0)")
    ax3.scatter([0.0], [0.0], color="#2C3E50", marker="x", s=70, zorder=5, label="Titik Kesetimbangan (0, 0)")
    ax3.set_title(
        "Diagram Fasa Osilator Harmonik Teredam (Simpangan vs Kecepatan)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel("Simpangan x (m)", fontsize=10.5)
    ax3.set_ylabel("Kecepatan v = dx/dt (m/s)", fontsize=10.5)
    ax3.grid(True, linestyle=":", alpha=0.65)
    ax3.legend(loc="upper right", frameon=True, fontsize=9.5)
    fig3.tight_layout()
    p3 = VIS_DIR / "VISUALISASI - (Heun Method) Diagram Fasa Osilator Teredam.png"
    fig3.savefig(p3, dpi=200)
    plt.close(fig3)
    saved_paths.append(p3)

    return saved_paths


def main() -> None:
    """Titik masuk utama simulasi osilator harmonik teredam Metode Heun."""
    cfg = OscillatorConfig()
    data = run_simulation(cfg)

    print("[SIMULASI OSILATOR HARMONIK TEREDAM METODE HEUN]")
    print(
        f"Parameter : m={cfg.m} kg | k={cfg.k} N/m | b={cfg.b} Ns/m | "
        f"x0={cfg.x0} m | v0={cfg.v0} m/s"
    )
    print(
        f"Karakter  : rezim={data['regime']} | Delta={data['discriminant']:.2f} | "
        f"alpha={data['gamma']:.4f} 1/s | omega_d={data['omega_d']:.6f} rad/s"
    )
    print(
        f"Langkah 1 : t=0.1 s | x1={data['x_heun'][1]:.6f} m | "
        f"v1={data['v_heun'][1]:.8f} m/s"
    )
    print("-" * 78)
    print(
        f"{'t [s]':>6} | {'x_Heun [m]':>12} | {'x_Eksak [m]':>12} | "
        f"{'|e_x| [m]':>11} | {'E_Heun [J]':>11} | {'E_Eksak [J]':>11}"
    )
    print("-" * 78)
    for i, t in enumerate(data["ts"]):
        if abs(t - round(t)) < 1e-9:
            print(
                f"{t:6.1f} | {data['x_heun'][i]:12.6f} | {data['x_exact'][i]:12.6f} | "
                f"{data['abs_err_x'][i]:11.6f} | {data['energy_heun'][i]:11.4f} | "
                f"{data['energy_exact'][i]:11.4f}"
            )
    print("-" * 78)

    mc = data["metrics_coarse"]
    mf = data["metrics_fine"]
    print("[RINGKASAN METRIK GALAT]")
    print(
        f"Langkah h=0.10 s : MAE={mc['mae']:.6f} m | RMSE={mc['rmse']:.6f} m | "
        f"MaxAbsErr={mc['max_abs_error']:.6f} m"
    )
    print(
        f"Langkah h=0.01 s : MAE={mf['mae']:.6f} m | RMSE={mf['rmse']:.6f} m | "
        f"MaxAbsErr={mf['max_abs_error']:.6f} m"
    )

    csv_path = OUT_DIR / "LAPORAN - (Heun Method) Simulasi Osilator Teredam.csv"
    save_csv_report(data, csv_path)
    plots = generate_plots(cfg, data)

    print(f"\nLaporan CSV tersimpan di : {csv_path}")
    for p in plots:
        print(f"Visualisasi tersimpan di : {p}")


if __name__ == "__main__":
    main()
