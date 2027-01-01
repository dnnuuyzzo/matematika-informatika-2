"""
Perbandingan Solver RK4 Mandiri vs SciPy (solve_ivp RK45 dengan Deteksi Kejadian).

Skrip ini membandingkan kinerja implementasi Runge-Kutta Orde 4 (RK4) mandiri
(h = 0.05 s dan h = 0.01 s) melawan solver adaptif scipy.integrate.solve_ivp
(metode RK45 dengan fungsi events untuk deteksi tumbukan tanah y = 0 dan titik
puncak v_y = 0) pada dua kasus uji:
1. Proyektil pada medan gravitasi ideal (v0 = 40 m/s, theta = 45 deg, c_d/m = 0)
   dibandingkan terhadap solusi analitik eksak.
2. Proyektil pada medan gravitasi + hambatan udara kuadratik non-linear
   (v0 = 40 m/s, theta = 45 deg, c_d/m = 0.015 m^-1) dibandingkan terhadap referensi
   presisi tinggi DOP853 (rtol = 1e-12, atol = 1e-14).

RUMUS MATEMATIS:
- Sistem PDB Proyektil 2D:
      dx/dt = v_x,   dy/dt = v_y
      dv_x/dt = -(c_d / m) * v * v_x,   dv_y/dt = -g - (c_d / m) * v * v_y
- Deteksi kejadian tumbukan tanah: g_hit(t, y) = y = 0 dengan arah menurun (direction = -1).
- Deteksi titik puncak lintasan:   g_peak(t, y) = v_y = 0 dengan arah menurun (direction = -1).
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
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

rk = importlib.import_module("LIBRARY - (Runge-Kutta Method) Math Library")


def solve_projectile_scipy(
    v0: float,
    angle_deg: float,
    g: float = 9.8,
    drag_over_m: float = 0.0,
    method: str = "RK45",
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> Dict[str, object]:
    """Menyelesaikan lintasan proyektil menggunakan scipy.integrate.solve_ivp dengan events."""
    rad = math.radians(angle_deg)
    y0 = [0.0, 0.0, v0 * math.cos(rad), v0 * math.sin(rad)]

    def ode_rhs(t: float, s: np.ndarray) -> list[float]:
        _ = t
        vx, vy = float(s[2]), float(s[3])
        if drag_over_m == 0.0:
            return [vx, vy, 0.0, -g]
        spd = math.hypot(vx, vy)
        return [vx, vy, -drag_over_m * spd * vx, -g - drag_over_m * spd * vy]

    def hit_ground(t: float, s: np.ndarray) -> float:
        _ = t
        return float(s[1])

    hit_ground.terminal = True
    hit_ground.direction = -1

    def reach_peak(t: float, s: np.ndarray) -> float:
        _ = t
        return float(s[3])

    reach_peak.terminal = False
    reach_peak.direction = -1

    sol = solve_ivp(
        ode_rhs,
        (0.0, 120.0),
        y0,
        method=method,
        events=[hit_ground, reach_peak],
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )
    assert sol.success and len(sol.t_events[0]) > 0
    t_hit = float(sol.t_events[0][0])
    s_hit = sol.y_events[0][0]
    h_max = float(sol.y_events[1][0][1]) if len(sol.t_events[1]) > 0 else float(np.max(sol.y[1]))

    t_plot = np.linspace(0.0, t_hit, 300)
    y_plot = sol.sol(t_plot)

    return {
        "t": t_plot.tolist(),
        "x": y_plot[0].tolist(),
        "y": y_plot[1].tolist(),
        "range_m": float(s_hit[0]),
        "max_height_m": h_max,
        "flight_time_s": t_hit,
        "nfev": int(sol.nfev),
    }


def run_benchmark_case(
    case_name: str, v0: float, angle_deg: float, drag_over_m: float, g: float = 9.8
) -> List[Dict[str, object]]:
    """Menjalankan perbandingan RK4 mandiri vs SciPy RK45 pada satu kasus uji."""
    if drag_over_m == 0.0:
        ref = rk.exact_projectile_metrics(v0, angle_deg, g=g)
        ref_r, ref_h, ref_t = ref["range_m"], ref["max_height_m"], ref["flight_time_s"]
    else:
        ref_sp = solve_projectile_scipy(
            v0, angle_deg, g=g, drag_over_m=drag_over_m, method="DOP853", rtol=1e-12, atol=1e-14
        )
        ref_r, ref_h, ref_t = ref_sp["range_m"], ref_sp["max_height_m"], ref_sp["flight_time_s"]

    repeats = 12
    rows: List[Dict[str, object]] = []

    for h_val in [0.05, 0.01]:
        t0 = time.perf_counter()
        sim = None
        for _ in range(repeats):
            sim = rk.simulate_projectile(
                v0, angle_deg, h=h_val, g=g, drag_over_m=drag_over_m, method="rk4"
            )
        elapsed_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
        assert sim is not None
        rows.append(
            {
                "case": case_name,
                "solver": f"RK4 Mandiri (h={h_val})",
                "range_m": sim["range_m"],
                "max_height_m": sim["max_height_m"],
                "flight_time_s": sim["flight_time_s"],
                "err_r": abs(sim["range_m"] - ref_r),
                "err_h": abs(sim["max_height_m"] - ref_h),
                "err_t": abs(sim["flight_time_s"] - ref_t),
                "nfev": sim["nfev"],
                "time_ms": elapsed_ms,
                "x": sim["x"],
                "y": sim["y"],
            }
        )

    t0 = time.perf_counter()
    sp = None
    for _ in range(repeats):
        sp = solve_projectile_scipy(
            v0, angle_deg, g=g, drag_over_m=drag_over_m, method="RK45", rtol=1e-8, atol=1e-10
        )
    elapsed_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
    assert sp is not None
    rows.append(
        {
            "case": case_name,
            "solver": "SciPy RK45 (adaptif)",
            "range_m": sp["range_m"],
            "max_height_m": sp["max_height_m"],
            "flight_time_s": sp["flight_time_s"],
            "err_r": abs(sp["range_m"] - ref_r),
            "err_h": abs(sp["max_height_m"] - ref_h),
            "err_t": abs(sp["flight_time_s"] - ref_t),
            "nfev": sp["nfev"],
            "time_ms": elapsed_ms,
            "x": sp["x"],
            "y": sp["y"],
        }
    )
    return rows


def generate_plots(
    ideal_rows: List[Dict[str, object]], drag_rows: List[Dict[str, object]]
) -> tuple[Path, Path]:
    """Menyimpan dua grafik perbandingan terpisah (1 grafik per file PNG)."""
    # Grafik 1: Perbandingan kurva lintasan RK4 Mandiri vs SciPy RK45 (Ideal & Hambatan Udara)
    fig1, ax1 = plt.subplots(figsize=(8.8, 5.2))
    m_ideal = ideal_rows[1]  # RK4 Mandiri h=0.01
    s_ideal = ideal_rows[2]  # SciPy RK45
    m_drag = drag_rows[1]    # RK4 Mandiri h=0.01
    s_drag = drag_rows[2]    # SciPy RK45

    ax1.plot(s_ideal["x"], s_ideal["y"], color="#1B365D", linewidth=2.4, label="Ideal: SciPy RK45 (adaptif)")
    ax1.plot(
        m_ideal["x"][::12],
        m_ideal["y"][::12],
        "o",
        color="#2E86C1",
        markersize=4.5,
        markerfacecolor="white",
        markeredgewidth=1.3,
        label=f"Ideal: RK4 Mandiri h=0.01 (|dR|={m_ideal['err_r']:.1e} m)",
    )
    ax1.plot(s_drag["x"], s_drag["y"], color="#922B21", linewidth=2.4, label="Hambatan (c_d/m=0.015): SciPy RK45")
    ax1.plot(
        m_drag["x"][::12],
        m_drag["y"][::12],
        "s",
        color="#E67E22",
        markersize=4.5,
        markerfacecolor="white",
        markeredgewidth=1.3,
        label=f"Hambatan: RK4 Mandiri h=0.01 (|dR|={m_drag['err_r']:.1e} m)",
    )
    ax1.axhline(0.0, color="#444444", linewidth=1.0)
    ax1.set_title(
        "Verifikasi Lintasan Peluru: RK4 Mandiri vs SciPy solve_ivp RK45 (v0 = 40 m/s, 45 deg)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Jarak Horizontal x (m)", fontsize=10.5)
    ax1.set_ylabel("Ketinggian y (m)", fontsize=10.5)
    ax1.set_ylim(0.0, 52.0)
    ax1.grid(True, linestyle=":", alpha=0.65)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.8)
    fig1.tight_layout()
    p1 = (
        VIS_DIR
        / "VISUALISASI - (Runge-Kutta Method) Perbandingan Lintasan Manual RK4 vs SciPy RK45.png"
    )
    fig1.savefig(p1, dpi=200)
    plt.close(fig1)

    # Grafik 2: Efisiensi & Galat Jarak pada Kasus Hambatan Udara Non-Linear
    fig2, ax2 = plt.subplots(figsize=(8.8, 5.2))
    colors = ["#D35400", "#1F618D", "#27AE60"]
    annot_pos = [
        (-10, -16, "right"),
        (-10, 10, "right"),
        (10, 8, "left"),
    ]
    for row, color, (ox, oy, ha_align) in zip(drag_rows, colors, annot_pos):
        err_plot = max(row["err_r"], 1e-14)
        ax2.scatter(
            [row["nfev"]],
            [err_plot],
            s=140,
            color=color,
            edgecolors="#1B2631",
            linewidth=1.1,
            zorder=4,
            label=f"{row['solver']} | nfev={row['nfev']}, {row['time_ms']:.2f} ms, |dR|={row['err_r']:.2e} m",
        )
        ax2.annotate(
            row["solver"],
            (row["nfev"], err_plot),
            textcoords="offset points",
            xytext=(ox, oy),
            ha=ha_align,
            fontsize=9.0,
        )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(140, 2800)
    ax2.set_ylim(5e-10, 4e-6)
    ax2.set_title(
        "Perbandingan Efisiensi & Galat Jarak (c_d/m = 0.015): RK4 Mandiri vs SciPy RK45",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Jumlah Evaluasi Fungsi nfev (skala log)", fontsize=10.5)
    ax2.set_ylabel("Galat Jarak Horizontal |R - R_ref| (m, skala log)", fontsize=10.5)
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    fig2.tight_layout()
    p2 = (
        VIS_DIR
        / "VISUALISASI - (Runge-Kutta Method) Perbandingan Efisiensi dan Galat Manual vs SciPy.png"
    )
    fig2.savefig(p2, dpi=200)
    plt.close(fig2)

    return p1, p2


def main() -> None:
    """Menjalankan tolok ukur perbandingan dan mencetak tabel hasil."""
    ideal_rows = run_benchmark_case("Proyektil Ideal (c_d/m = 0)", 40.0, 45.0, 0.0)
    drag_rows = run_benchmark_case("Proyektil Hambatan (c_d/m = 0.015)", 40.0, 45.0, 0.015)

    for label, rows in [("KASUS 1: MEDAN GRAVITASI IDEAL", ideal_rows), ("KASUS 2: HAMBATAN UDARA NON-LINEAR", drag_rows)]:
        print("\n" + "=" * 96)
        print(f"{label} (v0 = 40 m/s, sudut = 45 deg, g = 9.8 m/s^2)")
        print("=" * 96)
        print(
            f"{'Solver':<24} | {'R (m)':>10} | {'|dR| (m)':>10} | "
            f"{'|dH| (m)':>10} | {'|dT| (s)':>10} | {'nfev':>6} | {'Waktu (ms)':>10}"
        )
        print("-" * 96)
        for r in rows:
            print(
                f"{r['solver']:<24} | {r['range_m']:10.5f} | {r['err_r']:10.2e} | "
                f"{r['err_h']:10.2e} | {r['err_t']:10.2e} | {r['nfev']:6d} | {r['time_ms']:10.3f}"
            )

    p1, p2 = generate_plots(ideal_rows, drag_rows)
    print(f"\nVisualisasi tersimpan:\n  - {p1}\n  - {p2}")


if __name__ == "__main__":
    main()
