"""
Eksperimen Matematis Mandiri: Sifat Konvergensi, Fenomena Gibbs, Lanczos, dan Parseval.

Skrip ini mengeksekusi tiga skenario eksperimen komputasional Deret Fourier:
1. Perbandingan laju konvergensi RMSE terhadap jumlah harmonik N untuk tiga gelombang
   periodik berbeda kehalusan: Kotak (diskontinu, b_k ~ 1/k), Gigi Gergaji
   (diskontinu, b_k ~ 1/k), dan Segitiga (kontinu piecewise-linear, a_k ~ 1/k^2).
2. Analisis Fenomena Gibbs pada gelombang kotak saat N in {5, 15, 51, 101} yang
   memperlihatkan overshoot persisten sekitar 8.95% dari tinggi lompatan, serta
   efektivitas peredam faktor sigma Lanczos.
3. Pembuktian numerik Teorema Parseval (konservasi daya domain waktu vs akumulasi
   daya spektrum harmonik) dan verifikasi matriks ortogonalitas basis Fourier.

RUMUS MATEMATIS:
1. Laju peluruhan koefisien & galat L^2:
       Diskontinu (Kotak/Gigi Gergaji): |c_k| = O(1 / k)   => RMSE(N) = O(N^{-1/2})
       Kontinu C^0 (Segitiga):          |c_k| = O(1 / k^2) => RMSE(N) = O(N^{-3/2})
2. Overshoot asimtotik Fenomena Gibbs pada lompatan 2A:
       lim_{N -> inf} max S_N(t) = A * (2 / pi) * Si(pi) ~= 1.17898 * A
       Persentase overshoot terhadap lompatan 2A ~= 8.949%
3. Faktor sigma Lanczos:
       sigma_k = sin(pi * k / (N + 1)) / (pi * k / (N + 1))
4. Teorema Parseval & Ortogonalitas Basis:
       (1 / T) * integral_0^T |f(t)|^2 dt = (a_0 / 2)^2 + (1 / 2) * sum_{k=1}^{inf} (a_k^2 + b_k^2)
       <phi_i, phi_j> = (2 / T) * integral_0^T phi_i(t) * phi_j(t) dt = delta_{ij}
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

fs_lib = importlib.import_module("LIBRARY - (Fourier Series) Math Library")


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


def run_scenario_1_convergence() -> List[Dict[str, object]]:
    """Skenario 1: Perbandingan laju konvergensi RMSE gelombang Kotak, Gigi Gergaji, dan Segitiga."""
    T = 1.0
    A = 1.0
    orders = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50]

    # Gunakan koefisien numerik Simpson 1/3 mandiri hingga N=50
    c_sq = fs_lib.compute_fourier_coefficients(lambda t: fs_lib.square_wave(t, A, T), T, 50, n_subintervals=2400)
    c_saw = fs_lib.compute_fourier_coefficients(lambda t: fs_lib.sawtooth_wave(t, A, T), T, 50, n_subintervals=2400)
    c_tri = fs_lib.compute_fourier_coefficients(lambda t: fs_lib.triangle_wave(t, A, T), T, 50, n_subintervals=2400)

    rmse_sq: List[float] = []
    rmse_saw: List[float] = []
    rmse_tri: List[float] = []
    rows: List[Dict[str, object]] = []

    for n in orders:
        m_sq = fs_lib.compute_error_metrics(
            lambda t: fs_lib.square_wave(t, A, T), T, c_sq["a0"], c_sq["ak"][:n], c_sq["bk"][:n], 2000
        )
        m_saw = fs_lib.compute_error_metrics(
            lambda t: fs_lib.sawtooth_wave(t, A, T), T, c_saw["a0"], c_saw["ak"][:n], c_saw["bk"][:n], 2000
        )
        m_tri = fs_lib.compute_error_metrics(
            lambda t: fs_lib.triangle_wave(t, A, T), T, c_tri["a0"], c_tri["ak"][:n], c_tri["bk"][:n], 2000
        )
        rmse_sq.append(m_sq["rmse"])
        rmse_saw.append(m_saw["rmse"])
        rmse_tri.append(m_tri["rmse"])
        rows.append(
            {
                "skenario": "Konvergensi",
                "parameter_N": n,
                "metrik_1_kotak_rmse": m_sq["rmse"],
                "metrik_2_gergaji_rmse": m_saw["rmse"],
                "metrik_3_segitiga_rmse": m_tri["rmse"],
            }
        )

    # Estimasi kemiringan konvergensi empiris pada skala log-log
    slope_sq = np.polyfit(np.log10(orders[2:]), np.log10(rmse_sq[2:]), 1)[0]
    slope_saw = np.polyfit(np.log10(orders[2:]), np.log10(rmse_saw[2:]), 1)[0]
    slope_tri = np.polyfit(np.log10(orders[2:]), np.log10(rmse_tri[2:]), 1)[0]
    print(
        f"[Skenario 1] Kemiringan empiris log(RMSE) vs log(N): "
        f"Kotak={slope_sq:.2f} (teori -0.50), Gigi Gergaji={slope_saw:.2f} (teori -0.50), "
        f"Segitiga={slope_tri:.2f} (teori -1.50)"
    )

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.loglog(orders, rmse_sq, "o-", linewidth=2.1, color="#d95f02", label=f"Gelombang Kotak ($b_k \\propto 1/k$, slope $\\approx {slope_sq:.2f}$)")
    ax.loglog(orders, rmse_saw, "s-", linewidth=2.1, color="#1f78b4", label=f"Gigi Gergaji ($b_k \\propto 1/k$, slope $\\approx {slope_saw:.2f}$)")
    ax.loglog(orders, rmse_tri, "^-", linewidth=2.1, color="#1b9e77", label=f"Gelombang Segitiga ($a_k \\propto 1/k^2$, slope $\\approx {slope_tri:.2f}$)")

    # Garis referensi kemiringan teoritis
    n_arr = np.array(orders, dtype=float)
    ax.loglog(n_arr, 0.70 * (n_arr ** -0.5), ":", color="#666666", linewidth=1.3, label="Referensi $O(N^{-1/2})$")
    ax.loglog(n_arr, 0.25 * (n_arr ** -1.5), "-.", color="#888888", linewidth=1.3, label="Referensi $O(N^{-3/2})$")

    ax.set_title("Perbandingan Laju Konvergensi RMSE Deret Fourier (Skala Log-Log)")
    ax.set_xlabel("Jumlah Harmonik $N$")
    ax.set_ylabel("Galat Aproksimasi RMSE ($L^2$)")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fourier Series) Laju Konvergensi Tiga Gelombang.png", dpi=200)
    plt.close(fig)
    return rows


def run_scenario_2_gibbs_and_lanczos() -> List[Dict[str, object]]:
    """Skenario 2: Fenomena Gibbs gelombang kotak dan redaman faktor sigma Lanczos."""
    T = 1.0
    A = 1.0
    ns = [5, 15, 51, 101]
    t_grid = np.linspace(0.0, T, 2400, endpoint=False)
    sq_exact_vals = np.array([fs_lib.square_wave(float(t), A, T) for t in t_grid], dtype=float)

    rows: List[Dict[str, object]] = []

    # Grafik 2A: Fenomena Gibbs untuk N = 5, 15, 51, 101
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_grid, sq_exact_vals, color="#222222", linewidth=1.8, linestyle="--", label="Gelombang Kotak Ideal")
    palette = ["#6baed6", "#3182bd", "#e6550d", "#b2182b"]

    for n, col in zip(ns, palette):
        coeffs = fs_lib.square_exact_coefficients(n, amplitude=A)
        y_raw = np.array(
            fs_lib.evaluate_fourier_series(t_grid.tolist(), coeffs["a0"], coeffs["ak"], coeffs["bk"], T, use_lanczos=False),
            dtype=float,
        )
        y_lan = np.array(
            fs_lib.evaluate_fourier_series(t_grid.tolist(), coeffs["a0"], coeffs["ak"], coeffs["bk"], T, use_lanczos=True),
            dtype=float,
        )
        peak_raw = float(np.max(y_raw))
        peak_lan = float(np.max(y_lan))
        overshoot_raw_pct = 100.0 * (peak_raw - A) / (2.0 * A)
        overshoot_lan_pct = 100.0 * (peak_lan - A) / (2.0 * A)
        print(
            f"[Skenario 2] N={n:>3} | Puncak Raw={peak_raw:.5f} (Overshoot {overshoot_raw_pct:.2f}% lompatan) "
            f"| Puncak Lanczos={peak_lan:.5f} (Overshoot {overshoot_lan_pct:.2f}%)"
        )
        rows.append(
            {
                "skenario": "Gibbs_Lanczos",
                "parameter_N": n,
                "metrik_1_kotak_rmse": peak_raw,
                "metrik_2_gergaji_rmse": overshoot_raw_pct,
                "metrik_3_segitiga_rmse": overshoot_lan_pct,
            }
        )
        ax.plot(t_grid, y_raw, color=col, linewidth=1.6, label=f"$N={n}$ (Puncak = {peak_raw:.3f}, +{overshoot_raw_pct:.2f}%)")

    ax.axhline(1.17898, color="#756bb1", linestyle=":", linewidth=1.4, label="Batas Asimtotik Gibbs ($\\approx 1.179$)")
    ax.set_title("Fenomena Gibbs pada Gelombang Kotak untuk $N \\in \\{5, 15, 51, 101\\}$")
    ax.set_xlabel("Waktu Ternormalisasi $t / T$")
    ax.set_ylabel("Amplitudo $S_N(t)$")
    ax.set_xlim(0.0, 0.55)
    ax.set_ylim(-0.35, 1.38)
    ax.grid(True)
    ax.legend(loc="lower center", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fourier Series) Fenomena Gibbs Gelombang Kotak.png", dpi=200)
    plt.close(fig)

    # Grafik 2B: Zoom redaman Fenomena Gibbs dengan faktor sigma Lanczos pada N = 51
    n_zoom = 51
    t_zoom = np.linspace(0.0, 0.25, 1200)
    coeffs_51 = fs_lib.square_exact_coefficients(n_zoom, amplitude=A)
    y_raw_51 = np.array(
        fs_lib.evaluate_fourier_series(t_zoom.tolist(), coeffs_51["a0"], coeffs_51["ak"], coeffs_51["bk"], T, False),
        dtype=float,
    )
    y_lan_51 = np.array(
        fs_lib.evaluate_fourier_series(t_zoom.tolist(), coeffs_51["a0"], coeffs_51["ak"], coeffs_51["bk"], T, True),
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.5, label="Nilai Ideal (+1.0)")
    ax.plot(
        t_zoom,
        y_raw_51,
        color="#d95f02",
        linewidth=2.0,
        label=f"Deret Fourier Standar ($N=51$, Puncak = {np.max(y_raw_51):.4f})",
    )
    ax.plot(
        t_zoom,
        y_lan_51,
        color="#1b9e77",
        linewidth=2.3,
        label=f"Dengan Faktor Sigma Lanczos ($N=51$, Puncak = {np.max(y_lan_51):.4f})",
    )
    ax.set_title("Peredaman Fenomena Gibbs di Dekat Diskontinuitas dengan Faktor Sigma Lanczos")
    ax.set_xlabel("Waktu Ternormalisasi $t / T$ (Zoom Wilayah Diskontinuitas)")
    ax.set_ylabel("Amplitudo $S_{51}(t)$")
    ax.set_xlim(0.0, 0.25)
    ax.set_ylim(0.0, 1.28)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fourier Series) Redaman Gibbs Faktor Lanczos.png", dpi=200)
    plt.close(fig)

    return rows


def run_scenario_3_parseval_and_orthogonality() -> None:
    """Skenario 3: Pembuktian numerik Teorema Parseval dan matriks ortogonalitas basis."""
    T = 1.0
    A = 1.0
    max_n = 25

    saw_fn = lambda t: fs_lib.sawtooth_wave(t, A, T)
    sq_fn = lambda t: fs_lib.square_wave(t, A, T)
    tri_fn = lambda t: fs_lib.triangle_wave(t, A, T)

    c_saw = fs_lib.compute_fourier_coefficients(saw_fn, T, max_n, 2000)
    c_sq = fs_lib.compute_fourier_coefficients(sq_fn, T, max_n, 2000)
    c_tri = fs_lib.compute_fourier_coefficients(tri_fn, T, max_n, 2000)

    ns = list(range(1, max_n + 1))
    ratio_saw = []
    ratio_sq = []
    ratio_tri = []

    for n in ns:
        ratio_saw.append(100.0 * fs_lib.verify_parseval(saw_fn, T, c_saw["a0"], c_saw["ak"][:n], c_saw["bk"][:n], 2000)["energy_ratio"])
        ratio_sq.append(100.0 * fs_lib.verify_parseval(sq_fn, T, c_sq["a0"], c_sq["ak"][:n], c_sq["bk"][:n], 2000)["energy_ratio"])
        ratio_tri.append(100.0 * fs_lib.verify_parseval(tri_fn, T, c_tri["a0"], c_tri["ak"][:n], c_tri["bk"][:n], 2000)["energy_ratio"])

    print(
        f"[Skenario 3] Parseval pada N={max_n}: Energi tertangkap -> "
        f"Segitiga={ratio_tri[-1]:.4f}%, Gigi Gergaji={ratio_saw[-1]:.4f}%, Kotak={ratio_sq[-1]:.4f}%"
    )

    # Grafik 3A: Akumulasi energi Parseval (%) vs jumlah harmonik N
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(ns, ratio_tri, "^-", color="#1b9e77", linewidth=2.1, markersize=5.5, label="Gelombang Segitiga (cepat mencapai ~100%)")
    ax.plot(ns, ratio_sq, "o-", color="#d95f02", linewidth=2.1, markersize=5.5, label="Gelombang Kotak")
    ax.plot(ns, ratio_saw, "s-", color="#1f78b4", linewidth=2.1, markersize=5.5, label="Gelombang Gigi Gergaji")
    ax.axhline(100.0, color="#333333", linestyle="--", linewidth=1.3, label="Batas Konservasi Energi Parseval (100%)")

    ax.set_title("Verifikasi Teorema Parseval: Akumulasi Energi Domain Frekuensi terhadap $N$")
    ax.set_xlabel("Jumlah Harmonik $N$")
    ax.set_ylabel("Persentase Energi Total Tertangkap (%)")
    ax.set_xlim(1, max_n)
    ax.set_ylim(55.0, 103.5)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fourier Series) Verifikasi Teorema Parseval.png", dpi=200)
    plt.close(fig)

    # Grafik 3B: Heatmap Matriks Ortogonalitas Basis Fourier (I_7 untuk M=3)
    labels, matrix = fs_lib.check_orthogonality_matrix(period=T, max_order=3, n_subintervals=1000)
    mat_arr = np.array(matrix, dtype=float)
    max_off_diag = float(np.max(np.abs(mat_arr - np.eye(len(labels)))))
    print(f"[Skenario 3] Ortogonalitas Basis (7x7): Max |<phi_i, phi_j> - delta_ij| = {max_off_diag:.3e}")

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    im = ax.imshow(mat_arr, cmap="Blues", vmin=-0.05, vmax=1.05, aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Nilai Hasil Kali Dalam $\\langle \\phi_i, \\phi_j \\rangle$")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = float(mat_arr[i, j])
            disp_val = 0.0 if abs(val) < 1e-12 else val
            txt_color = "white" if disp_val > 0.5 else "#111111"
            ax.text(j, i, f"{disp_val:.2f}", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")

    ax.set_title(f"Matriks Ortogonalitas Basis Fourier ($\\max |G - I| = {max_off_diag:.1e}$)")
    ax.set_xlabel("Fungsi Basis $\\phi_j(t)$")
    ax.set_ylabel("Fungsi Basis $\\phi_i(t)$")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fourier Series) Matriks Ortogonalitas Basis Fourier.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Menjalankan seluruh skenario eksperimen matematis Deret Fourier."""
    configure_plot_style()
    print("=" * 78)
    print("EKSPERIMEN MATEMATIS MANDIRI: DERET FOURIER")
    print("=" * 78)

    rows_1 = run_scenario_1_convergence()
    rows_2 = run_scenario_2_gibbs_and_lanczos()
    run_scenario_3_parseval_and_orthogonality()

    all_rows = rows_1 + rows_2
    out_csv = OUT_DIR / "LAPORAN - (Fourier Series) Ringkasan Eksperimen Matematis.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Ringkasan eksperimen disimpan ke: {out_csv.name}")
    print("=" * 78)


if __name__ == "__main__":
    main()
