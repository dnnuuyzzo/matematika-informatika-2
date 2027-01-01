"""
Implementasi Transformasi Fourier Kontinu: Analisis Filter Low-Pass RC dan Modulasi AM.

Skrip ini mendemonstrasikan penerapan nyata Transformasi Fourier Kontinu (CFT)
mandiri pada dua sistem klasik teknik elektro dan telekomunikasi:
1. Filter Low-Pass RC Kontinu:
   Menghitung fungsi alih H(xi) dari respons impuls kausal h(t) = (1/RC) exp(-t/RC) u(t),
   menyaring sinyal kontinu campuran (informasi frekuensi rendah + interferensi frekuensi
   tinggi) melalui perkalian domain frekuensi Y(xi) = X(xi) * H(xi), merekonstruksi
   keluaran y(t) = F^{-1}{Y(xi)} via ICFT mandiri, serta memverifikasinya terhadap
   konvolusi kontinu langsung (x * h)(t).
2. Modulasi Amplitudo (AM / Double-Sideband Suppressed-Carrier):
   Menganalisis sinyal termodulasi s(t) = m(t) * cos(2*pi*f_carrier*t) dengan selubung
   pesan Gaussian m(t) = exp(-alpha*t^2), membuktikan sifat pergeseran frekuensi
   yang membentuk dua pita samping simetris pada +f_carrier dan -f_carrier.

RUMUS MATEMATIS:
1. Respons impuls & fungsi alih Filter Low-Pass RC (frekuensi cutoff f_c = 1 / (2*pi*RC)):
       h(t)  = (1 / (R*C)) * exp(-t / (R*C)) * u(t)
       H(xi) = F{h(t)} = 1 / (1 + i * 2 * pi * xi * R * C)
       |H(xi)| = 1 / sqrt(1 + (xi / f_c)^2),    |H(f_c)| = 1 / sqrt(2) ~= 0.7071 (-3.01 dB)
2. Penyaringan melalui Teorema Konvolusi:
       y(t) = (x * h)(t)  <==>  Y(xi) = X(xi) * H(xi)  ==>  y(t) = F^{-1}{X(xi) * H(xi)}
3. Modulasi Amplitudo (Teorema Pergeseran Frekuensi):
       s(t)  = exp(-alpha * t^2) * cos(2 * pi * f_carrier * t)
       S(xi) = 0.5 * M(xi - f_carrier) + 0.5 * M(xi + f_carrier)
       dengan M(xi) = sqrt(pi / alpha) * exp(-(pi^2 * xi^2) / alpha)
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
    """Menetapkan gaya visualisasi konsisten dan bersih."""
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


def run_rc_filter_analysis() -> List[Dict[str, object]]:
    """Bagian 1: Analisis respons frekuensi dan penyaringan sinyal pada Filter Low-Pass RC."""
    R_ohm = 1000.0
    f_cutoff = 4.0  # Hz
    C_farad = 1.0 / (2.0 * math.pi * f_cutoff * R_ohm)
    tau_rc = R_ohm * C_farad  # RC = 1 / (2*pi*f_c)
    inv_rc = 1.0 / tau_rc

    # Respons impuls h(t) = (1/RC) * exp(-t/RC) * u(t)
    h_func = lambda t: inv_rc * cft_lib.exp_decay_one_sided(t, decay=inv_rc)
    # Fungsi alih eksak H(xi) = 1 / (1 + i * 2*pi*xi*RC)
    h_exact = lambda xi: 1.0 / complex(1.0, 2.0 * math.pi * xi * tau_rc)

    # 1A. Verifikasi fungsi alih numerik CFT vs analitik pada xi in [0, 25] Hz
    xi_resp, _ = cft_lib.uniform_grid(0.0, 25.0, 125)
    t_h_grid, _ = cft_lib.uniform_grid(-1.2, 1.2, 1600)
    h_num = cft_lib.cft_numerical(h_func, xi_resp, t_grid=t_h_grid, method="simpson")
    h_ex = [h_exact(xi) for xi in xi_resp]
    err_h = cft_lib.compute_error_metrics(h_num, h_ex)

    mag_h_num = cft_lib.magnitude_spectrum(h_num)
    mag_h_ex = cft_lib.magnitude_spectrum(h_ex)
    mag_at_fc = abs(h_exact(f_cutoff))

    # Visualisasi 1: Respons Magnitudo Filter Low-Pass RC
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(xi_resp, mag_h_ex, color="#1f4e79", linewidth=2.3, label="Analitik $|H(\\xi)| = 1/\\sqrt{1+(\\xi/f_c)^2}$")
    ax.plot(
        xi_resp[::4],
        mag_h_num[::4],
        "o",
        color="#d95f02",
        markersize=5.5,
        label=f"CFT Numerik Mandiri (RMSE = {err_h['rmse']:.2e})",
    )
    ax.axvline(f_cutoff, color="#1b9e77", linestyle="--", linewidth=1.6, label=f"Frekuensi Cutoff $f_c = {f_cutoff:.1f}$ Hz")
    ax.axhline(1.0 / math.sqrt(2.0), color="#7570b3", linestyle=":", linewidth=1.5, label="Level $-3$ dB ($1/\\sqrt{2} \\approx 0.707$)")
    ax.scatter([f_cutoff], [mag_at_fc], color="#1b9e77", s=80, zorder=5)

    ax.set_title(f"Respons Magnitudo Filter Low-Pass RC ($R=1\\,\\mathrm{{k\\Omega}}, C={C_farad*1e6:.2f}\\,\\mathrm{{\\mu F}}, f_c={f_cutoff:.1f}$ Hz)")
    ax.set_xlabel("Frekuensi $\\xi$ (Hz)")
    ax.set_ylabel("Penguatan Magnitudo $|H(\\xi)|$")
    ax.set_xlim(0.0, 25.0)
    ax.set_ylim(0.0, 1.12)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Respons Magnitudo Filter RC.png", dpi=200)
    plt.close(fig)

    # 1B. Penyaringan sinyal kontinu x(t) = sinyal informasi 1.5 Hz + interferensi 18.0 Hz
    f_sig = 1.5
    f_noise = 18.0
    x_clean_fn = lambda t: math.exp(-0.6 * t * t) * math.cos(2.0 * math.pi * f_sig * t)
    x_in_fn = lambda t: x_clean_fn(t) + 0.65 * math.exp(-0.6 * t * t) * math.cos(2.0 * math.pi * f_noise * t)

    t_grid, _ = cft_lib.uniform_grid(-4.0, 4.0, 800)
    xi_grid, _ = cft_lib.uniform_grid(-26.0, 26.0, 640)

    x_samples = [x_in_fn(t) for t in t_grid]
    x_hat = cft_lib.cft_numerical(x_samples, xi_grid, t_grid=t_grid, method="simpson")
    # Perkalian domain frekuensi: Y(xi) = X(xi) * H(xi)
    y_hat = [xv * h_exact(xi) for xv, xi in zip(x_hat, xi_grid)]

    # Evaluasi y(t) di jendela fokus [-2.2, 2.2] via ICFT mandiri
    t_eval, _ = cft_lib.uniform_grid(-2.2, 2.2, 440)
    y_freq_domain = [z.real for z in cft_lib.icft_numerical(y_hat, t_eval, xi_grid=xi_grid, method="simpson")]
    # Verifikasi silang pada 45 titik dengan konvolusi kontinu langsung (x * h)(t)
    t_check, _ = cft_lib.uniform_grid(-2.0, 2.0, 40)
    y_conv_direct = [
        z.real for z in cft_lib.convolve_continuous(x_in_fn, h_func, t_check, -4.0, 4.0, n_subintervals=800, method="simpson")
    ]
    y_freq_check = [z.real for z in cft_lib.icft_numerical(y_hat, t_check, xi_grid=xi_grid, method="simpson")]
    err_conv_vs_icft = cft_lib.compute_error_metrics(y_freq_check, y_conv_direct)

    att_sig_db = 20.0 * math.log10(abs(h_exact(f_sig)))
    att_noise_db = 20.0 * math.log10(abs(h_exact(f_noise)))

    # Visualisasi 2: Sinyal Sebelum dan Sesudah Filter RC
    x_eval = [x_in_fn(t) for t in t_eval]
    x_clean_eval = [x_clean_fn(t) for t in t_eval]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_eval, x_eval, color="#9e9ac8", linewidth=1.35, alpha=0.85, label="Sinyal Masukan $x(t)$ (1.5 Hz + Derau 18 Hz)")
    ax.plot(t_eval, x_clean_eval, color="#1b9e77", linewidth=1.8, linestyle="--", label="Komponen Informasi Murni (1.5 Hz)")
    ax.plot(t_eval, y_freq_domain, color="#d95f02", linewidth=2.2, label="Keluaran Filter $y(t) = \\mathcal{F}^{-1}\\{X(\\xi)H(\\xi)\\}$")
    ax.plot(t_check[::2], y_conv_direct[::2], "o", color="#1f4e79", markersize=4.5, label="Verifikasi Konvolusi $(x * h)(t)$")

    ax.set_title("Penyaringan Sinyal Kontinu oleh Filter Low-Pass RC via Domain Frekuensi CFT")
    ax.set_xlabel("Waktu $t$ (detik)")
    ax.set_ylabel("Amplitudo Sinyal")
    ax.set_xlim(-2.2, 2.2)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Sinyal Sebelum dan Sesudah Filter RC.png", dpi=200)
    plt.close(fig)

    print(
        f"[Filter RC] f_c={f_cutoff:.1f} Hz | |H(f_c)|={mag_at_fc:.4f} | "
        f"RMSE H_num vs Eksak={err_h['rmse']:.3e} | Redaman 1.5 Hz={att_sig_db:.2f} dB | "
        f"Redaman 18 Hz={att_noise_db:.2f} dB | RMSE ICFT vs Konvolusi={err_conv_vs_icft['rmse']:.3e}"
    )

    return [
        {"sistem": "Filter_RC", "parameter": "f_cutoff_hz", "nilai": f_cutoff, "catatan": "1/(2*pi*RC)"},
        {"sistem": "Filter_RC", "parameter": "rmse_H_num_vs_eksak", "nilai": err_h["rmse"], "catatan": "CFT Simpson vs Analitik"},
        {"sistem": "Filter_RC", "parameter": "redaman_sinyal_1_5hz_db", "nilai": att_sig_db, "catatan": "Lolos pita"},
        {"sistem": "Filter_RC", "parameter": "redaman_derau_18hz_db", "nilai": att_noise_db, "catatan": "Teredam kuat"},
        {"sistem": "Filter_RC", "parameter": "rmse_icft_vs_konvolusi", "nilai": err_conv_vs_icft["rmse"], "catatan": "Verifikasi Teorema Konvolusi"},
    ]


def run_am_modulation_analysis() -> List[Dict[str, object]]:
    """Bagian 2: Analisis Modulasi Amplitudo (AM) dan Teorema Pergeseran Frekuensi."""
    alpha = 1.5
    f_carrier = 12.0  # Hz

    # Sinyal pesan Gaussian m(t) dan sinyal AM s(t) = m(t) * cos(2*pi*f_carrier*t)
    m_func = lambda t: cft_lib.gaussian_pulse(t, alpha=alpha)
    s_func = lambda t: m_func(t) * math.cos(2.0 * math.pi * f_carrier * t)

    # Spektrum teoritis dua pita samping: S(xi) = 0.5*M(xi - f_c) + 0.5*M(xi + f_c)
    s_exact = lambda xi: 0.5 * (
        cft_lib.gaussian_cft_exact(xi - f_carrier, alpha=alpha)
        + cft_lib.gaussian_cft_exact(xi + f_carrier, alpha=alpha)
    )

    t_grid, _ = cft_lib.uniform_grid(-4.0, 4.0, 1200)
    xi_grid, _ = cft_lib.uniform_grid(-20.0, 20.0, 400)

    s_hat_num = cft_lib.cft_numerical(s_func, xi_grid, t_grid=t_grid, method="simpson")
    s_hat_ex = [s_exact(xi) for xi in xi_grid]
    err_am = cft_lib.compute_error_metrics(s_hat_num, s_hat_ex)

    # Verifikasi konservasi energi Plancherel pada sinyal AM
    s_samples = [s_func(t) for t in t_grid]
    planch_am = cft_lib.verify_plancherel(t_grid, s_samples, xi_grid, s_hat_num, method="simpson")

    # Visualisasi 3: Sinyal Modulasi AM Domain Waktu
    t_plot = np.linspace(-2.5, 2.5, 1000)
    m_plot = np.array([m_func(float(t)) for t in t_plot])
    s_plot = np.array([s_func(float(t)) for t in t_plot])

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(t_plot, s_plot, color="#1f78b4", linewidth=1.6, label=f"Sinyal AM $s(t) = e^{{-{alpha}t^2}}\\cos(2\\pi \\cdot {f_carrier:.0f}t)$")
    ax.plot(t_plot, m_plot, color="#d95f02", linestyle="--", linewidth=2.0, label="Selubung Pesan $+m(t) = e^{-1.5 t^2}$")
    ax.plot(t_plot, -m_plot, color="#d95f02", linestyle="--", linewidth=2.0, label="Selubung Pesan $-m(t)$")
    ax.axhline(0.0, color="#666666", linewidth=0.8)

    ax.set_title(f"Sinyal Modulasi Amplitudo (AM) pada Domain Waktu ($f_c = {f_carrier:.0f}$ Hz)")
    ax.set_xlabel("Waktu $t$ (detik)")
    ax.set_ylabel("Amplitudo $s(t)$")
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-1.18, 1.18)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Sinyal Modulasi AM Domain Waktu.png", dpi=200)
    plt.close(fig)

    # Visualisasi 4: Spektrum CFT Sinyal AM (Dua Pita Samping di +- f_carrier)
    mag_num = cft_lib.magnitude_spectrum(s_hat_num)
    mag_ex = cft_lib.magnitude_spectrum(s_hat_ex)
    mag_baseband = [abs(cft_lib.gaussian_cft_exact(xi, alpha=alpha)) for xi in xi_grid]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(xi_grid, mag_baseband, color="#999999", linestyle=":", linewidth=1.8, label="Spektrum Pesan Baseband $|M(\\xi)|$")
    ax.plot(xi_grid, mag_ex, color="#1f4e79", linewidth=2.3, label="Spektrum AM Eksak $|\\hat{s}(\\xi)|$ (Pita Samping $\\pm 12$ Hz)")
    ax.plot(
        xi_grid[::5],
        mag_num[::5],
        "o",
        color="#d95f02",
        markersize=4.8,
        label=f"CFT Numerik Mandiri (RMSE = {err_am['rmse']:.2e})",
    )
    ax.axvline(-f_carrier, color="#1b9e77", linestyle="--", linewidth=1.2)
    ax.axvline(f_carrier, color="#1b9e77", linestyle="--", linewidth=1.2)

    ax.set_title("Spektrum CFT Sinyal Modulasi AM: Pembuktian Pergeseran Frekuensi ke $\\pm f_c$")
    ax.set_xlabel("Frekuensi $\\xi$ (Hz)")
    ax.set_ylabel("Magnitudo Spektrum $|\\hat{s}(\\xi)|$")
    ax.set_xlim(-20.0, 20.0)
    ax.set_ylim(0.0, max(mag_baseband) * 1.15)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Spektrum CFT Modulasi AM.png", dpi=200)
    plt.close(fig)

    print(
        f"[Modulasi AM] f_carrier={f_carrier:.1f} Hz | RMSE CFT vs Eksak={err_am['rmse']:.3e} | "
        f"Energi Waktu={planch_am['time_energy']:.6f} | Energi Frekuensi={planch_am['freq_energy']:.6f} "
        f"(RelErr={planch_am['relative_error']:.2e})"
    )

    return [
        {"sistem": "Modulasi_AM", "parameter": "f_carrier_hz", "nilai": f_carrier, "catatan": "Pergeseran pita samping"},
        {"sistem": "Modulasi_AM", "parameter": "rmse_cft_vs_eksak", "nilai": err_am["rmse"], "catatan": "CFT Simpson vs Analitik"},
        {"sistem": "Modulasi_AM", "parameter": "energi_waktu", "nilai": planch_am["time_energy"], "catatan": "Integral |s(t)|^2 dt"},
        {"sistem": "Modulasi_AM", "parameter": "energi_frekuensi", "nilai": planch_am["freq_energy"], "catatan": "Integral |S(xi)|^2 dxi"},
        {"sistem": "Modulasi_AM", "parameter": "galat_relatif_plancherel", "nilai": planch_am["relative_error"], "catatan": "Konservasi energi"},
    ]


def main() -> None:
    """Menjalankan seluruh studi kasus implementasi CFT (Filter RC & Modulasi AM)."""
    configure_plot_style()
    print("=" * 82)
    print("IMPLEMENTASI CFT: ANALISIS FILTER LOW-PASS RC & MODULASI AMPLITUDO (AM)")
    print("=" * 82)

    rows = run_rc_filter_analysis() + run_am_modulation_analysis()
    out_csv = OUT_DIR / "LAPORAN - (Continuous Fourier Transform) Filter RC dan Modulasi AM.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("-" * 82)
    print(f"Laporan CSV tersimpan: {out_csv.name}")
    print("=" * 82)


if __name__ == "__main__":
    main()
