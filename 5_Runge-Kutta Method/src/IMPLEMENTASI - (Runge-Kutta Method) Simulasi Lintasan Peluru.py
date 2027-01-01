"""
Implementasi Metode Runge-Kutta Orde 4 (RK4) pada Simulasi Lintasan Peluru 2D.

Skrip ini mensimulasikan lintasan proyektil pada medan gravitasi bumi (g = 9.8 m/s^2)
menggunakan library matematis mandiri Metode RK4 pada seluruh kombinasi kecepatan awal
v_0 in {20, 30, 40} m/s dan sudut peluncuran theta in {30, 45, 60} derajat dengan
ukuran langkah h = 0.01 s. Hasil numerik (Jarak Horizontal R, Tinggi Maksimum H_max,
dan Waktu Tempuh T) diverifikasi terhadap solusi analitik eksak, dilanjutkan dengan
simulasi lintasan non-linear dengan hambatan udara kuadratik (c_d/m in {0.0, 0.005, 0.015} m^-1).

Output yang dihasilkan:
- Tabel CSV lengkap: outputs/LAPORAN - (Runge-Kutta Method) Simulasi Lintasan Peluru.csv
- Lima grafik terpisah (1 grafik per file PNG) di folder visualisasi/.

RUMUS MATEMATIS:
- Sistem PDB Lintasan Peluru 2D dengan vektor keadaan y = [x, y, v_x, v_y]^T:
      dx/dt   = v_x
      dy/dt   = v_y
      dv_x/dt = -(c_d / m) * v * v_x
      dv_y/dt = -g - (c_d / m) * v * v_y,   dengan v = sqrt(v_x^2 + v_y^2)
- Skema Runge-Kutta Orde 4 (RK4 Klasik):
      k_1 = f(t_n, y_n)
      k_2 = f(t_n + h/2, y_n + (h/2) * k_1)
      k_3 = f(t_n + h/2, y_n + (h/2) * k_2)
      k_4 = f(t_n + h,   y_n + h * k_3)
      y_{n+1} = y_n + (h / 6) * (k_1 + 2*k_2 + 2*k_3 + k_4)
- Solusi Analitik Eksak Medan Gravitasi Ideal (c_d / m = 0):
      R     = (v_0^2 * sin(2 * theta)) / g
      H_max = (v_0^2 * sin^2(theta)) / (2 * g)
      T     = (2 * v_0 * sin(theta)) / g
"""

from __future__ import annotations

import csv
import importlib
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

rk = importlib.import_module("LIBRARY - (Runge-Kutta Method) Math Library")


def run_ideal_matrix(
    velocities: List[float], angles: List[float], g: float = 9.8, h: float = 0.01
) -> List[Dict[str, object]]:
    """Menjalankan simulasi proyektil ideal RK4 pada seluruh kombinasi (v0, theta)."""
    rows: List[Dict[str, object]] = []
    for v0 in velocities:
        for angle in angles:
            sim = rk.simulate_projectile(
                v0=v0, angle_deg=angle, h=h, g=g, drag_over_m=0.0, method="rk4"
            )
            ex = rk.exact_projectile_metrics(v0=v0, angle_deg=angle, g=g)
            rows.append(
                {
                    "mode": "ideal",
                    "v0_ms": v0,
                    "sudut_deg": angle,
                    "drag_over_m": 0.0,
                    "jarak_rk4_m": sim["range_m"],
                    "jarak_eksak_m": ex["range_m"],
                    "galat_jarak_m": abs(sim["range_m"] - ex["range_m"]),
                    "tinggi_rk4_m": sim["max_height_m"],
                    "tinggi_eksak_m": ex["max_height_m"],
                    "galat_tinggi_m": abs(sim["max_height_m"] - ex["max_height_m"]),
                    "waktu_rk4_s": sim["flight_time_s"],
                    "waktu_eksak_s": ex["flight_time_s"],
                    "galat_waktu_s": abs(sim["flight_time_s"] - ex["flight_time_s"]),
                    "nfev": sim["nfev"],
                    "sim": sim,
                }
            )
    return rows


def run_drag_cases(
    v0: float, angle: float, drag_values: List[float], g: float = 9.8, h: float = 0.01
) -> List[Dict[str, object]]:
    """Menjalankan simulasi proyektil berhambatan udara kuadratik non-linear."""
    rows: List[Dict[str, object]] = []
    for drag in drag_values:
        sim = rk.simulate_projectile(
            v0=v0, angle_deg=angle, h=h, g=g, drag_over_m=drag, method="rk4"
        )
        ex = rk.exact_projectile_metrics(v0=v0, angle_deg=angle, g=g) if drag == 0.0 else None
        rows.append(
            {
                "mode": "ideal" if drag == 0.0 else "hambatan_kuadratik",
                "v0_ms": v0,
                "sudut_deg": angle,
                "drag_over_m": drag,
                "jarak_rk4_m": sim["range_m"],
                "jarak_eksak_m": ex["range_m"] if ex else float("nan"),
                "galat_jarak_m": abs(sim["range_m"] - ex["range_m"]) if ex else float("nan"),
                "tinggi_rk4_m": sim["max_height_m"],
                "tinggi_eksak_m": ex["max_height_m"] if ex else float("nan"),
                "galat_tinggi_m": (
                    abs(sim["max_height_m"] - ex["max_height_m"]) if ex else float("nan")
                ),
                "waktu_rk4_s": sim["flight_time_s"],
                "waktu_eksak_s": ex["flight_time_s"] if ex else float("nan"),
                "galat_waktu_s": (
                    abs(sim["flight_time_s"] - ex["flight_time_s"]) if ex else float("nan")
                ),
                "nfev": sim["nfev"],
                "sim": sim,
            }
        )
    return rows


def save_csv_report(
    ideal_rows: List[Dict[str, object]],
    drag_rows: List[Dict[str, object]],
    csv_path: Path,
) -> None:
    """Menyimpan seluruh hasil simulasi ideal dan hambatan udara ke file CSV."""
    headers = [
        "mode",
        "v0_ms",
        "sudut_deg",
        "drag_over_m_per_m",
        "jarak_rk4_m",
        "jarak_eksak_m",
        "galat_jarak_m",
        "tinggi_rk4_m",
        "tinggi_eksak_m",
        "galat_tinggi_m",
        "waktu_rk4_s",
        "waktu_eksak_s",
        "galat_waktu_s",
        "nfev",
    ]

    def fmt(val: float, spec: str = ".6f") -> str:
        return "" if val != val else format(val, spec)

    combined = ideal_rows + [r for r in drag_rows if r["drag_over_m"] > 0.0]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for r in combined:
            writer.writerow(
                [
                    r["mode"],
                    f"{r['v0_ms']:.1f}",
                    f"{r['sudut_deg']:.1f}",
                    f"{r['drag_over_m']:.4f}",
                    fmt(r["jarak_rk4_m"], ".6f"),
                    fmt(r["jarak_eksak_m"], ".6f"),
                    fmt(r["galat_jarak_m"], ".3e"),
                    fmt(r["tinggi_rk4_m"], ".6f"),
                    fmt(r["tinggi_eksak_m"], ".6f"),
                    fmt(r["galat_tinggi_m"], ".3e"),
                    fmt(r["waktu_rk4_s"], ".6f"),
                    fmt(r["waktu_eksak_s"], ".6f"),
                    fmt(r["galat_waktu_s"], ".3e"),
                    r["nfev"],
                ]
            )


def generate_plots(
    ideal_rows: List[Dict[str, object]],
    drag_rows: List[Dict[str, object]],
    velocities: List[float],
    angles: List[float],
) -> List[Path]:
    """Menghasilkan lima visualisasi terpisah (1 grafik = 1 file PNG, >= 180 DPI)."""
    saved: List[Path] = []
    angle_colors = {30.0: "#1F618D", 45.0: "#C0392B", 60.0: "#27AE60"}
    angle_markers = {30.0: "o", 45.0: "s", 60.0: "^"}

    # Grafik 1: Lintasan Peluru Variasi Sudut (v0 = 30 m/s, theta = 30, 45, 60 deg)
    fig1, ax1 = plt.subplots(figsize=(8.8, 5.2))
    for angle in angles:
        row = next(r for r in ideal_rows if r["v0_ms"] == 30.0 and r["sudut_deg"] == angle)
        sim = row["sim"]
        ax1.plot(
            sim["x"],
            sim["y"],
            linewidth=2.2,
            color=angle_colors[angle],
            label=(
                f"theta = {angle:.0f} deg  "
                f"(R = {row['jarak_rk4_m']:.2f} m, H_max = {row['tinggi_rk4_m']:.2f} m)"
            ),
        )
    ax1.axhline(0.0, color="#444444", linewidth=1.0)
    ax1.set_title(
        "Lintasan Peluru RK4 pada Variasi Sudut Peluncuran (v0 = 30 m/s, g = 9.8 m/s^2)",
        fontsize=11.6,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Jarak Horizontal x (m)", fontsize=10.5)
    ax1.set_ylabel("Ketinggian y (m)", fontsize=10.5)
    ax1.set_ylim(bottom=0.0)
    ax1.grid(True, linestyle=":", alpha=0.65)
    ax1.legend(loc="upper right", frameon=True, fontsize=9.2)
    fig1.tight_layout()
    p1 = VIS_DIR / "VISUALISASI - (Runge-Kutta Method) Lintasan Peluru Variasi Sudut.png"
    fig1.savefig(p1, dpi=200)
    plt.close(fig1)
    saved.append(p1)

    # Grafik 2: Jarak Horizontal vs Kecepatan Awal
    fig2, ax2 = plt.subplots(figsize=(8.8, 5.2))
    for angle in angles:
        rs = [
            next(r["jarak_rk4_m"] for r in ideal_rows if r["v0_ms"] == v and r["sudut_deg"] == angle)
            for v in velocities
        ]
        ls = "--" if angle == 60.0 else "-"
        ax2.plot(
            velocities,
            rs,
            linestyle=ls,
            marker=angle_markers[angle],
            linewidth=2.1,
            markersize=7.5,
            color=angle_colors[angle],
            label=f"Sudut {angle:.0f} deg (RK4 = Eksak)",
        )
    ax2.set_title(
        "Hubungan Jarak Horizontal (R) terhadap Kecepatan Awal (v0)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Kecepatan Awal v0 (m/s)", fontsize=10.5)
    ax2.set_ylabel("Jarak Horizontal R (m)", fontsize=10.5)
    ax2.set_xticks(velocities)
    ax2.grid(True, linestyle=":", alpha=0.65)
    ax2.legend(loc="upper left", frameon=True, fontsize=9.5)
    fig2.tight_layout()
    p2 = VIS_DIR / "VISUALISASI - (Runge-Kutta Method) Jarak Horizontal vs Kecepatan Awal.png"
    fig2.savefig(p2, dpi=200)
    plt.close(fig2)
    saved.append(p2)

    # Grafik 3: Tinggi Maksimum vs Kecepatan Awal
    fig3, ax3 = plt.subplots(figsize=(8.8, 5.2))
    for angle in angles:
        hs = [
            next(r["tinggi_rk4_m"] for r in ideal_rows if r["v0_ms"] == v and r["sudut_deg"] == angle)
            for v in velocities
        ]
        ax3.plot(
            velocities,
            hs,
            marker=angle_markers[angle],
            linewidth=2.1,
            markersize=7.5,
            color=angle_colors[angle],
            label=f"Sudut {angle:.0f} deg",
        )
    ax3.set_title(
        "Hubungan Tinggi Maksimum (H_max) terhadap Kecepatan Awal (v0)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel("Kecepatan Awal v0 (m/s)", fontsize=10.5)
    ax3.set_ylabel("Tinggi Maksimum H_max (m)", fontsize=10.5)
    ax3.set_xticks(velocities)
    ax3.grid(True, linestyle=":", alpha=0.65)
    ax3.legend(loc="upper left", frameon=True, fontsize=9.5)
    fig3.tight_layout()
    p3 = VIS_DIR / "VISUALISASI - (Runge-Kutta Method) Tinggi Maksimum vs Kecepatan Awal.png"
    fig3.savefig(p3, dpi=200)
    plt.close(fig3)
    saved.append(p3)

    # Grafik 4: Waktu Tempuh vs Kecepatan Awal
    fig4, ax4 = plt.subplots(figsize=(8.8, 5.2))
    for angle in angles:
        ts_val = [
            next(r["waktu_rk4_s"] for r in ideal_rows if r["v0_ms"] == v and r["sudut_deg"] == angle)
            for v in velocities
        ]
        ax4.plot(
            velocities,
            ts_val,
            marker=angle_markers[angle],
            linewidth=2.1,
            markersize=7.5,
            color=angle_colors[angle],
            label=f"Sudut {angle:.0f} deg",
        )
    ax4.set_title(
        "Hubungan Waktu Tempuh Total (T) terhadap Kecepatan Awal (v0)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax4.set_xlabel("Kecepatan Awal v0 (m/s)", fontsize=10.5)
    ax4.set_ylabel("Waktu Tempuh T (s)", fontsize=10.5)
    ax4.set_xticks(velocities)
    ax4.grid(True, linestyle=":", alpha=0.65)
    ax4.legend(loc="upper left", frameon=True, fontsize=9.5)
    fig4.tight_layout()
    p4 = VIS_DIR / "VISUALISASI - (Runge-Kutta Method) Waktu Tempuh vs Kecepatan Awal.png"
    fig4.savefig(p4, dpi=200)
    plt.close(fig4)
    saved.append(p4)

    # Grafik 5: Pengaruh Hambatan Udara Kuadratik Non-Linear
    fig5, ax5 = plt.subplots(figsize=(8.8, 5.2))
    drag_colors = ["#1B365D", "#D35400", "#8E44AD"]
    drag_styles = ["-", "--", "-."]
    for row, color, ls in zip(drag_rows, drag_colors, drag_styles):
        sim = row["sim"]
        drag_lbl = "Vakum (c_d/m = 0.000)" if row["drag_over_m"] == 0.0 else f"c_d/m = {row['drag_over_m']:.3f} m^-1"
        ax5.plot(
            sim["x"],
            sim["y"],
            linestyle=ls,
            linewidth=2.2,
            color=color,
            label=(
                f"{drag_lbl}  |  R = {row['jarak_rk4_m']:.2f} m, "
                f"H_max = {row['tinggi_rk4_m']:.2f} m, T = {row['waktu_rk4_s']:.2f} s"
            ),
        )
    ax5.axhline(0.0, color="#444444", linewidth=1.0)
    ax5.set_title(
        "Pengaruh Hambatan Udara Non-Linear pada Lintasan Peluru (v0 = 40 m/s, 45 deg)",
        fontsize=11.2,
        fontweight="bold",
        pad=10,
    )
    ax5.set_xlabel("Jarak Horizontal x (m)", fontsize=10.5)
    ax5.set_ylabel("Ketinggian y (m)", fontsize=10.5)
    ax5.set_ylim(0.0, 52.0)
    ax5.grid(True, linestyle=":", alpha=0.65)
    ax5.legend(loc="upper right", frameon=True, fontsize=8.8)
    fig5.tight_layout()
    p5 = VIS_DIR / "VISUALISASI - (Runge-Kutta Method) Pengaruh Hambatan Udara Non-Linear.png"
    fig5.savefig(p5, dpi=200)
    plt.close(fig5)
    saved.append(p5)

    return saved


def main() -> None:
    """Titik masuk utama simulasi lintasan peluru Metode RK4."""
    velocities = [20.0, 30.0, 40.0]
    angles = [30.0, 45.0, 60.0]
    drag_values = [0.0, 0.005, 0.015]
    g, h = 9.8, 0.01

    ideal_rows = run_ideal_matrix(velocities, angles, g=g, h=h)
    drag_rows = run_drag_cases(40.0, 45.0, drag_values, g=g, h=h)

    print("=" * 102)
    print("SIMULASI LINTASAN PELURU 2D DENGAN METODE RUNGE-KUTTA ORDE 4 (g = 9.8 m/s^2, h = 0.01 s)")
    print("=" * 102)
    print(
        f"{'v0 (m/s)':>8} | {'Sudut':>6} | {'R_RK4 (m)':>10} | {'R_Eksak (m)':>11} | "
        f"{'H_RK4 (m)':>10} | {'H_Eksak (m)':>11} | {'T_RK4 (s)':>10} | {'MaxGalat':>10}"
    )
    print("-" * 102)
    for r in ideal_rows:
        max_g = max(r["galat_jarak_m"], r["galat_tinggi_m"], r["galat_waktu_s"])
        print(
            f"{r['v0_ms']:8.1f} | {r['sudut_deg']:5.0f}° | {r['jarak_rk4_m']:10.4f} | "
            f"{r['jarak_eksak_m']:11.4f} | {r['tinggi_rk4_m']:10.4f} | "
            f"{r['tinggi_eksak_m']:11.4f} | {r['waktu_rk4_s']:10.4f} | {max_g:10.2e}"
        )

    print("\n" + "-" * 102)
    print("SIMULASI HAMBATAN UDARA KUADRATIK NON-LINEAR (v0 = 40 m/s, sudut = 45 deg)")
    print("-" * 102)
    print(
        f"{'c_d/m (1/m)':>12} | {'Jarak R (m)':>12} | {'Tinggi H_max (m)':>17} | "
        f"{'Waktu T (s)':>12} | {'Reduksi R (%)':>14}"
    )
    print("-" * 102)
    r_vac = drag_rows[0]["jarak_rk4_m"]
    for r in drag_rows:
        red_pct = (1.0 - r["jarak_rk4_m"] / r_vac) * 100.0
        print(
            f"{r['drag_over_m']:12.4f} | {r['jarak_rk4_m']:12.4f} | "
            f"{r['tinggi_rk4_m']:17.4f} | {r['waktu_rk4_s']:12.4f} | {red_pct:13.2f}%"
        )

    csv_path = OUT_DIR / "LAPORAN - (Runge-Kutta Method) Simulasi Lintasan Peluru.csv"
    save_csv_report(ideal_rows, drag_rows, csv_path)
    plots = generate_plots(ideal_rows, drag_rows, velocities, angles)

    print(f"\nLaporan CSV tersimpan di: {csv_path}")
    for p in plots:
        print(f"Visualisasi tersimpan di: {p}")


if __name__ == "__main__":
    main()
