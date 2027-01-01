"""
Eksperimen Matematis Mandiri: Pasangan Eksak, Ketidakpastian, Konvolusi, dan Plancherel CFT.

Skrip ini menjalankan tiga skenario eksperimen matematis Transformasi Fourier Kontinu:
1. Verifikasi 4 pasangan CFT analitis eksak: Pulsa Gaussian, Pulsa Persegi (Rect-Sinc),
   Eksponensial Satu Sisi, dan Eksponensial Dua Sisi (numerik Simpson 1/3 vs eksak).
2. Pembuktian Prinsip Ketidakpastian / Time-Frequency Scaling pada pulsa Gaussian
   untuk alpha in {0.5, 2.0, 8.0}: semakin sempit pulsa di domain waktu, semakin
   lebar spektrumnya di domain frekuensi dengan produk konstan Delta_t * Delta_xi = 1/(4*pi).
3. Pembuktian Teorema Konvolusi (f * g <-> F * G) serta Teorema Plancherel
   (konservasi energi domain waktu dan frekuensi) pada empat sinyal kontinu.

RUMUS MATEMATIS:
1. Pasangan Gaussian:            exp(-alpha * t^2)  <-> sqrt(pi/alpha) * exp(-pi^2 * xi^2 / alpha)
2. Pasangan Rect-Sinc:           rect(t / T)        <-> T * sinc(T * xi)
3. Pasangan Eksponensial 1-sisi: exp(-a * t) * u(t) <-> 1 / (a + i * 2 * pi * xi)
4. Pasangan Eksponensial 2-sisi: exp(-a * |t|)      <-> 2a / (a^2 + (2 * pi * xi)^2)
5. Prinsip Ketidakpastian:       Delta_t * Delta_xi >= 1 / (4 * pi) ~= 0.079577
6. Teorema Konvolusi:            (f * g)(t) = F^{-1}{F(xi) * G(xi)}
7. Teorema Plancherel:           integral |f(t)|^2 dt = integral |F(xi)|^2 dxi
"""

from __future__ import annotations

import csv
import importlib
import math
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"

OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

cft_lib = importlib.import_module("LIBRARY - (Continuous Fourier Transform) Math Library")


def configure_plot_style() -> None:
    """Menetapkan gaya visualisasi seragam untuk seluruh grafik eksperimen."""
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 9.3,
            "grid.alpha": 0.32,
            "grid.linestyle": "--",
        }
    )


def run_scenario_1_exact_pairs() -> List[Dict[str, object]]:
    """Skenario 1: Verifikasi 4 pasangan CFT eksak (numerik Simpson 1/3 vs analitik)."""
    xi_grid, _ = cft_lib.uniform_grid(-4.0, 4.0, 160)

    # 1) Gaussian (alpha = 2.0)
    t_g, _ = cft_lib.uniform_grid(-6.0, 6.0, 800)
    g_num = cft_lib.cft_numerical(lambda t: cft_lib.gaussian_pulse(t, 2.0), xi_grid, t_grid=t_g, method="simpson")
    g_ex = [cft_lib.gaussian_cft_exact(x, 2.0) for x in xi_grid]
    err_g = cft_lib.compute_error_metrics(g_num, g_ex)

    # 2) Rect -> Sinc (T = 2.0)
    t_r, _ = cft_lib.uniform_grid(-5.0, 5.0, 2000)
    r_num = cft_lib.cft_numerical(lambda t: cft_lib.rect_pulse(t, 2.0), xi_grid, t_grid=t_r, method="simpson")
    r_ex = [cft_lib.rect_cft_exact(x, 2.0) for x in xi_grid]
    err_r = cft_lib.compute_error_metrics(r_num, r_ex)

    # 3) Eksponensial 1-sisi (a = 2.5)
    t_e, _ = cft_lib.uniform_grid(-10.0, 10.0, 2400)
    e1_num = cft_lib.cft_numerical(lambda t: cft_lib.exp_decay_one_sided(t, 2.5), xi_grid, t_grid=t_e, method="simpson")
    e1_ex = [cft_lib.exp_decay_one_sided_cft_exact(x, 2.5) for x in xi_grid]
    err_e1 = cft_lib.compute_error_metrics(e1_num, e1_ex)

    # 4) Eksponensial 2-sisi (a = 2.0)
    e2_num = cft_lib.cft_numerical(lambda t: cft_lib.exp_decay_two_sided(t, 2.0), xi_grid, t_grid=t_e, method="simpson")
    e2_ex = [cft_lib.exp_decay_two_sided_cft_exact(x, 2.0) for x in xi_grid]
    err_e2 = cft_lib.compute_error_metrics(e2_num, e2_ex)

    print(f"[Skenario 1] Gaussian (a=2.0)         : RMSE={err_g['rmse']:.3e}, MaxErr={err_g['max_abs_error']:.3e}")
    print(f"[Skenario 1] Rect-Sinc (T=2.0)        : RMSE={err_r['rmse']:.3e}, MaxErr={err_r['max_abs_error']:.3e}")
    print(f"[Skenario 1] Eksponensial 1-sisi (2.5): RMSE={err_e1['rmse']:.3e}, MaxErr={err_e1['max_abs_error']:.3e}")
    print(f"[Skenario 1] Eksponensial 2-sisi (2.0): RMSE={err_e2['rmse']:.3e}, MaxErr={err_e2['max_abs_error']:.3e}")

    # Visualisasi 1A: Pasangan Gaussian, Eksponensial 1-sisi (Magnitudo), dan Eksponensial 2-sisi
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(xi_grid, cft_lib.magnitude_spectrum(g_ex), color="#1f78b4", linewidth=2.2, label="Gaussian Eksak $|\\hat{f}(\\xi)|$ ($\\alpha=2$)")
    ax.plot(xi_grid[::6], cft_lib.magnitude_spectrum(g_num)[::6], "o", color="#1f78b4", markersize=4.5)
    ax.plot(xi_grid, cft_lib.magnitude_spectrum(e2_ex), color="#d95f02", linewidth=2.2, label="Eksponensial 2-Sisi Eksak ($a=2$)")
    ax.plot(xi_grid[::6], cft_lib.magnitude_spectrum(e2_num)[::6], "s", color="#d95f02", markersize=4.5)
    ax.plot(xi_grid, cft_lib.magnitude_spectrum(e1_ex), color="#1b9e77", linewidth=2.2, label="Eksponensial 1-Sisi Eksak ($a=2.5$)")
    ax.plot(xi_grid[::6], cft_lib.magnitude_spectrum(e1_num)[::6], "^", color="#1b9e77", markersize=4.8)
    ax.plot([], [], "ko", markersize=4.5, label="Titik: CFT Numerik Simpson 1/3 Mandiri")

    ax.set_title("Verifikasi Spektrum Magnitudo CFT: Gaussian dan Peluruhan Eksponensial")
    ax.set_xlabel("Frekuensi $\\xi$ (Hz)")
    ax.set_ylabel("Magnitudo Spektrum $|\\hat{f}(\\xi)|$")
    ax.set_xlim(-4.0, 4.0)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Pasangan CFT Gaussian dan Eksponensial.png", dpi=200)
    plt.close(fig)

    # Visualisasi 1B: Pasangan Pulsa Persegi -> Sinc (bernilai real bertanda)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(xi_grid, [z.real for z in r_ex], color="#1f4e79", linewidth=2.3, label="Analitik $T\\,\\mathrm{sinc}(T\\xi)$ ($T=2$)")
    ax.plot(
        xi_grid[::4],
        [z.real for z in r_num][::4],
        "o",
        color="#d95f02",
        markersize=4.8,
        label=f"CFT Numerik Mandiri (RMSE = {err_r['rmse']:.2e})",
    )
    ax.axhline(0.0, color="#555555", linewidth=0.9)
    ax.set_title("Verifikasi Pasangan CFT Pulsa Persegi $\\mathrm{rect}(t/2) \\leftrightarrow 2\\,\\mathrm{sinc}(2\\xi)$")
    ax.set_xlabel("Frekuensi $\\xi$ (Hz)")
    ax.set_ylabel("Nilai Spektrum Real $\\hat{f}(\\xi)$")
    ax.set_xlim(-4.0, 4.0)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Pasangan CFT Pulsa Persegi ke Sinc.png", dpi=200)
    plt.close(fig)

    return [
        {"skenario": "Pasangan_Eksak", "kasus": "Gaussian_a2", "nilai_1": err_g["rmse"], "nilai_2": err_g["max_abs_error"]},
        {"skenario": "Pasangan_Eksak", "kasus": "Rect_Sinc_T2", "nilai_1": err_r["rmse"], "nilai_2": err_r["max_abs_error"]},
        {"skenario": "Pasangan_Eksak", "kasus": "Exp_1Sisi_a2.5", "nilai_1": err_e1["rmse"], "nilai_2": err_e1["max_abs_error"]},
        {"skenario": "Pasangan_Eksak", "kasus": "Exp_2Sisi_a2.0", "nilai_1": err_e2["rmse"], "nilai_2": err_e2["max_abs_error"]},
    ]


def run_scenario_2_uncertainty() -> List[Dict[str, object]]:
    """Skenario 2: Pembuktian Time-Frequency Scaling & Prinsip Ketidakpastian pada Pulsa Gaussian."""
    alphas = [0.5, 2.0, 8.0]
    colors = ["#1f78b4", "#1b9e77", "#d95f02"]
    t_grid, _ = cft_lib.uniform_grid(-6.0, 6.0, 600)
    xi_grid, _ = cft_lib.uniform_grid(-4.0, 4.0, 600)

    rows: List[Dict[str, object]] = []
    time_curves = []
    freq_curves = []
    labels = []

    for alpha in alphas:
        f_vals = [cft_lib.gaussian_pulse(t, alpha) for t in t_grid]
        f_hat = cft_lib.cft_numerical(f_vals, xi_grid, t_grid=t_grid, method="simpson")
        unc = cft_lib.compute_uncertainty_product(t_grid, f_vals, xi_grid, f_hat, method="simpson")
        print(
            f"[Skenario 2] alpha={alpha:.1f} | Delta_t={unc['delta_t']:.5f} | Delta_xi={unc['delta_xi']:.5f} | "
            f"Produk={unc['product']:.6f} (Batas 1/(4*pi)={unc['lower_bound']:.6f})"
        )
        time_curves.append(f_vals)
        freq_curves.append(cft_lib.magnitude_spectrum(f_hat))
        labels.append(
            f"$\\alpha={alpha:.1f}$ ($\\Delta t={unc['delta_t']:.3f}, \\Delta\\xi={unc['delta_xi']:.3f}, \\Delta t\\Delta\\xi={unc['product']:.4f}$)"
        )
        rows.append(
            {
                "skenario": "Ketidakpastian",
                "kasus": f"Gaussian_alpha_{alpha}",
                "nilai_1": unc["delta_t"],
                "nilai_2": unc["product"],
            }
        )

    # Visualisasi 2A: Domain Waktu (makin besar alpha -> makin sempit)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for curve, col, lbl in zip(time_curves, colors, labels):
        ax.plot(t_grid, curve, color=col, linewidth=2.2, label=lbl)
    ax.set_title("Penskalaan Domain Waktu Pulsa Gaussian $f(t) = e^{-\\alpha t^2}$")
    ax.set_xlabel("Waktu $t$ (detik)")
    ax.set_ylabel("Amplitudo $f(t)$")
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(-0.04, 1.12)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Penskalaan Waktu Pulsa Gaussian.png", dpi=200)
    plt.close(fig)

    # Visualisasi 2B: Domain Frekuensi (makin besar alpha -> makin lebar)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for curve, col, lbl in zip(freq_curves, colors, labels):
        ax.plot(xi_grid, curve, color=col, linewidth=2.2, label=lbl)
    ax.set_title("Penskalaan Domain Frekuensi & Prinsip Ketidakpastian ($\\Delta t \\cdot \\Delta\\xi = \\frac{1}{4\\pi}$)")
    ax.set_xlabel("Frekuensi $\\xi$ (Hz)")
    ax.set_ylabel("Magnitudo Spektrum $|\\hat{f}(\\xi)|$")
    ax.set_xlim(-3.0, 3.0)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Penskalaan Frekuensi Prinsip Ketidakpastian.png",
        dpi=200,
    )
    plt.close(fig)

    return rows


def run_scenario_3_convolution_and_plancherel() -> List[Dict[str, object]]:
    """Skenario 3: Pembuktian Teorema Konvolusi dan Teorema Plancherel (konservasi energi)."""
    # 3A. Teorema Konvolusi: f(t)=exp(-t^2), g(t)=exp(-2t^2) => (f*g)(t)=sqrt(pi/3)*exp(-(2/3)t^2)
    f_fn = lambda t: cft_lib.gaussian_pulse(t, 1.0)
    g_fn = lambda t: cft_lib.gaussian_pulse(t, 2.0)
    t_eval, _ = cft_lib.uniform_grid(-3.5, 3.5, 140)
    xi_grid, _ = cft_lib.uniform_grid(-4.0, 4.0, 360)

    conv_direct = [z.real for z in cft_lib.convolve_continuous(f_fn, g_fn, t_eval, -6.0, 6.0, 400, "simpson")]
    f_hat = cft_lib.cft_numerical(f_fn, xi_grid, -6.0, 6.0, 400, method="simpson")
    g_hat = cft_lib.cft_numerical(g_fn, xi_grid, -6.0, 6.0, 400, method="simpson")
    prod_hat = [a * b for a, b in zip(f_hat, g_hat)]
    conv_via_cft = [z.real for z in cft_lib.icft_numerical(prod_hat, t_eval, xi_grid=xi_grid, method="simpson")]
    conv_exact = [math.sqrt(math.pi / 3.0) * math.exp(-(2.0 / 3.0) * t * t) for t in t_eval]

    err_dir = cft_lib.compute_error_metrics(conv_direct, conv_exact)
    err_cft = cft_lib.compute_error_metrics(conv_via_cft, conv_exact)
    print(f"[Skenario 3] Teorema Konvolusi | RMSE Langsung={err_dir['rmse']:.3e}, RMSE via CFT={err_cft['rmse']:.3e}")

    # Visualisasi 3A: Teorema Konvolusi
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_eval, conv_exact, color="#1f4e79", linewidth=2.4, label="Eksak $\\sqrt{\\pi/3}\\,e^{-(2/3)t^2}$")
    ax.plot(
        t_eval[::4],
        conv_direct[::4],
        "o",
        color="#1b9e77",
        markersize=5.2,
        label=f"Konvolusi Domain Waktu $(f * g)(t)$ (RMSE={err_dir['rmse']:.1e})",
    )
    ax.plot(
        t_eval[2::4],
        conv_via_cft[2::4],
        "x",
        color="#d95f02",
        markersize=6.0,
        markeredgewidth=1.8,
        label=f"Invers Produk CFT $\\mathcal{{F}}^{{-1}}\\{{\\hat{{f}}\\cdot\\hat{{g}}\\}}$ (RMSE={err_cft['rmse']:.1e})",
    )
    ax.set_title("Pembuktian Teorema Konvolusi Kontinu: $(f * g)(t) = \\mathcal{F}^{-1}\\{\\hat{f}(\\xi)\\hat{g}(\\xi)\\}$")
    ax.set_xlabel("Waktu $t$ (detik)")
    ax.set_ylabel("Nilai Konvolusi $(f * g)(t)$")
    ax.set_xlim(-3.5, 3.5)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Verifikasi Teorema Konvolusi.png", dpi=200)
    plt.close(fig)

    # 3B. Teorema Plancherel pada 4 sinyal kontinu berbeda
    test_cases = [
        ("Gaussian\n($\\alpha=1.0$)", lambda t: cft_lib.gaussian_pulse(t, 1.0), (-6.0, 6.0, 600), (-4.0, 4.0, 400)),
        ("Gaussian\n($\\alpha=2.5$)", lambda t: cft_lib.gaussian_pulse(t, 2.5), (-5.0, 5.0, 600), (-5.0, 5.0, 400)),
        ("Eksp. 2-Sisi\n($a=2.0$)", lambda t: cft_lib.exp_decay_two_sided(t, 2.0), (-10.0, 10.0, 1200), (-12.0, 12.0, 800)),
        ("Eksp. 1-Sisi\n($a=2.5$)", lambda t: cft_lib.exp_decay_one_sided(t, 2.5), (-10.0, 10.0, 2400), (-20.0, 20.0, 1200)),
    ]

    names: List[str] = []
    e_times: List[float] = []
    e_freqs: List[float] = []
    rows: List[Dict[str, object]] = [
        {"skenario": "Konvolusi", "kasus": "Gaussian_1_x_2", "nilai_1": err_dir["rmse"], "nilai_2": err_cft["rmse"]}
    ]

    for label, fn, (t0, t1, nt), (x0, x1, nx) in test_cases:
        tg, _ = cft_lib.uniform_grid(t0, t1, nt)
        xg, _ = cft_lib.uniform_grid(x0, x1, nx)
        fsamp = [fn(t) for t in tg]
        fspec = cft_lib.cft_numerical(fsamp, xg, t_grid=tg, method="simpson")
        pv = cft_lib.verify_plancherel(tg, fsamp, xg, fspec, method="simpson")
        names.append(label)
        e_times.append(pv["time_energy"])
        e_freqs.append(pv["freq_energy"])
        clean_name = label.replace("\n", " ")
        print(
            f"[Skenario 3] Plancherel {clean_name:<22} | E_waktu={pv['time_energy']:.6f} | "
            f"E_freq={pv['freq_energy']:.6f} | RelErr={pv['relative_error']:.2e}"
        )
        rows.append(
            {
                "skenario": "Plancherel",
                "kasus": clean_name,
                "nilai_1": pv["time_energy"],
                "nilai_2": pv["freq_energy"],
            }
        )

    # Visualisasi 3B: Perbandingan Energi Waktu vs Frekuensi (Plancherel)
    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(x - width / 2, e_times, width, color="#1f78b4", edgecolor="#222222", label="Energi Domain Waktu $\\int |f(t)|^2 dt$")
    b2 = ax.bar(x + width / 2, e_freqs, width, color="#1b9e77", edgecolor="#222222", label="Energi Domain Frekuensi $\\int |\\hat{f}(\\xi)|^2 d\\xi$")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.025, f"{h:.4f}", ha="center", va="bottom", fontsize=8.8)

    ax.set_title("Verifikasi Teorema Plancherel: Konservasi Energi Domain Waktu vs Frekuensi")
    ax.set_xlabel("Sinyal Uji Kontinu")
    ax.set_ylabel("Energi Total Sinyal")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.0, max(e_times + e_freqs) * 1.2)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Verifikasi Teorema Plancherel.png", dpi=200)
    plt.close(fig)

    return rows


def main() -> None:
    """Menjalankan seluruh skenario eksperimen matematis mandiri CFT."""
    configure_plot_style()
    print("=" * 84)
    print("EKSPERIMEN MATEMATIS MANDIRI: CONTINUOUS FOURIER TRANSFORM (CFT)")
    print("=" * 84)

    all_rows = (
        run_scenario_1_exact_pairs()
        + run_scenario_2_uncertainty()
        + run_scenario_3_convolution_and_plancherel()
    )
    out_csv = OUT_DIR / "LAPORAN - (Continuous Fourier Transform) Eksperimen Matematis.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print("-" * 84)
    print(f"Laporan CSV tersimpan: {out_csv.name}")
    print("=" * 84)


if __name__ == "__main__":
    main()
