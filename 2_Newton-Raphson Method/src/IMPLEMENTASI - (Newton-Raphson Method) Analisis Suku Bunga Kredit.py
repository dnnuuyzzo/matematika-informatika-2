"""Implementasi Utama: Analisis Suku Bunga Kredit Kendaraan dengan Metode Newton-Raphson.

Menentukan suku bunga bulanan dan suku bunga efektif tahunan dari skema kredit
angsuran tetap menggunakan persamaan Present Value anuitas akhir serta iterasi
Newton-Raphson untuk tenor 12, 24, dan 36 bulan.

RUMUS MATEMATIS:
- Pokok Kredit:
    PV = Harga_Jual - Uang_Muka
- Persamaan Present Value Anuitas Akhir:
    PV = C * (1 - (1 + j)^(-n)) / j
- Fungsi Non-Linear dan Turunannya:
    f(j)  = 1 - (1 + j)^(-n) - (PV / C) * j = 0
    f'(j) = n * (1 + j)^(-n - 1) - (PV / C)
- Iterasi Newton-Raphson:
    j_{k+1} = j_k - f(j_k) / f'(j_k)
- Suku Bunga Efektif Tahunan:
    i = (1 + j)^12 - 1
"""

from __future__ import annotations

import importlib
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

nr = importlib.import_module("LIBRARY - (Newton-Raphson Method) Math Library")


def run_credit_analysis() -> Dict[int, Dict[str, object]]:
    """Menjalankan perhitungan Newton-Raphson untuk tenor 12, 24, dan 36 bulan."""
    harga_jual = 20_430_000.0
    uang_muka = 2_500_000.0
    pokok_kredit = harga_jual - uang_muka

    # Pasangan tenor (bulan), cicilan per bulan (Rp), dan tebakan awal j_0
    skema_kredit = {
        12: {"cicilan": 2_007_000.0, "j0": 0.049895},
        24: {"cicilan": 1_411_000.0, "j0": 0.056630},
        36: {"cicilan": 930_000.0, "j0": 0.036990},
    }

    print("=== PROFIL DATA KREDIT KENDARAAN ===")
    print(f"Harga Jual   : Rp {harga_jual:>12,.0f}")
    print(f"Uang Muka    : Rp {uang_muka:>12,.0f}")
    print(f"Pokok Kredit : Rp {pokok_kredit:>12,.0f}\n")

    hasil_per_tenor: Dict[int, Dict[str, object]] = {}
    ringkasan_rows: List[Dict[str, object]] = []

    for tenor, info in skema_kredit.items():
        res = nr.solve_credit_interest(
            pv=pokok_kredit,
            payment=info["cicilan"],
            n_months=tenor,
            j0=info["j0"],
            tol=1e-5,
            max_iter=50,
        )
        hasil_per_tenor[tenor] = res

        print(f"--- TENOR {tenor} BULAN | Cicilan: Rp {info['cicilan']:,.0f} | j0 = {info['j0']:.6f} ---")
        print(f"{'Iter':>4} | {'j_k':>10} | {'f(j_k)':>12} | {'f_aksen(j_k)':>12} | {'|j_{k+1}-j_k|':>13}")
        print("-" * 62)
        for row in res["riwayat"]:
            print(
                f"{int(row['iterasi']):>4d} | {row['x_k']:10.6f} | {row['fx']:12.3e} | "
                f"{row['dfx']:12.4f} | {row['perubahan']:13.3e}"
            )
        print(
            f"Hasil: j_bulanan = {res['bunga_bulanan']:.6f} ({res['bunga_bulanan']*100:.4f}%/bln) | "
            f"i_tahunan = {res['bunga_efektif_tahunan']*100:.2f}%/thn | "
            f"Selisih PV = Rp {res['selisih_pv']:.4f}\n"
        )

        total_bayar = info["cicilan"] * tenor
        total_bunga = total_bayar - pokok_kredit
        ringkasan_rows.append(
            {
                "Tenor_Bulan": tenor,
                "Cicilan_Bulanan_Rp": info["cicilan"],
                "Tebakan_Awal_j0": info["j0"],
                "Bunga_Bulanan_Desimal": res["bunga_bulanan"],
                "Bunga_Bulanan_Persen": res["bunga_bulanan"] * 100.0,
                "Bunga_Efektif_Tahunan_Persen": res["bunga_efektif_tahunan"] * 100.0,
                "Total_Pembayaran_Rp": total_bayar,
                "Total_Bunga_Rp": total_bunga,
                "PV_Model_Rp": res["pv_model"],
                "Jumlah_Iterasi": res["jumlah_iterasi"],
            }
        )

    df_ringkas = pd.DataFrame(ringkasan_rows)
    df_ringkas.to_csv(OUT_DIR / "LAPORAN - (Newton-Raphson Method) Hasil Suku Bunga Kredit.csv", index=False)
    print("=== RINGKASAN PERBANDINGAN KETIGA TENOR ===")
    print(df_ringkas[["Tenor_Bulan", "Cicilan_Bulanan_Rp", "Bunga_Bulanan_Persen", "Bunga_Efektif_Tahunan_Persen", "Total_Bunga_Rp"]].to_string(index=False))
    return hasil_per_tenor


def save_visualizations(hasil_per_tenor: Dict[int, Dict[str, object]]) -> None:
    """Menyimpan 4 grafik terpisah (1 grafik = 1 PNG, 200 DPI) ke folder visualisasi."""
    plt.rcParams.update({"font.size": 10.5})
    colors = {12: "#1f77b4", 24: "#d62728", 36: "#2ca02c"}

    # 1. Kurva fungsi anuitas f(j) dan lokasi akar pada ketiga tenor
    j_grid = np.linspace(0.005, 0.085, 300)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    for tenor, res in hasil_per_tenor.items():
        pv = float(res["pokok_kredit"])
        pay = float(res["cicilan_bulanan"])
        f_vals = [nr.annuity_function(float(j), pv, pay, tenor) for j in j_grid]
        j_star = float(res["bunga_bulanan"])
        ax.plot(j_grid * 100.0, f_vals, color=colors[tenor], linewidth=2.2, label=f"Tenor {tenor} bln (akar = {j_star*100:.2f}%/bln)")
        ax.scatter([j_star * 100.0], [0.0], color=colors[tenor], edgecolor="black", s=65, zorder=5)
    ax.set_title("Kurva Fungsi Anuitas f(j) dan Titik Akar Suku Bunga Bulanan", fontweight="bold")
    ax.set_xlabel("Suku Bunga Bulanan j (%)")
    ax.set_ylabel("Nilai Fungsi f(j)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Newton-Raphson Method) Kurva Fungsi Anuitas Tiga Tenor.png", dpi=200)
    plt.close(fig)

    # 2. Konvergensi galat langkah |j_{k+1} - j_k| selama iterasi
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for tenor, res in hasil_per_tenor.items():
        iters = [int(r["iterasi"]) + 1 for r in res["riwayat"]]
        diffs = [max(float(r["perubahan"]), 1e-16) for r in res["riwayat"]]
        ax.semilogy(iters, diffs, marker="o", linewidth=2.2, color=colors[tenor], label=f"Tenor {tenor} bulan")
    ax.axhline(1e-5, color="gray", linestyle="--", linewidth=1.2, label="Batas Toleransi (1e-5)")
    ax.set_title("Konvergensi Cepat Metode Newton-Raphson pada Tiga Tenor Kredit", fontweight="bold")
    ax.set_xlabel("Iterasi ke-k")
    ax.set_ylabel("Perubahan Tebakan |j_{k+1} - j_k| (Skala Log)")
    ax.set_xticks([1, 2, 3, 4])
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Newton-Raphson Method) Konvergensi Galat Iterasi Kredit.png", dpi=200)
    plt.close(fig)

    # 3. Perbandingan Suku Bunga Bulanan vs Efektif Tahunan
    tenors = list(hasil_per_tenor.keys())
    labels = [f"{t} Bulan" for t in tenors]
    annual_rates = [float(hasil_per_tenor[t]["bunga_efektif_tahunan"]) * 100.0 for t in tenors]
    monthly_rates = [float(hasil_per_tenor[t]["bunga_bulanan"]) * 100.0 for t in tenors]

    x = np.arange(len(tenors))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(x - width / 2, monthly_rates, width, color="#4c78a8", label="Bunga Bulanan (%)")
    b2 = ax.bar(x + width / 2, annual_rates, width, color="#f58518", label="Bunga Efektif Tahunan (%)")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.2f}%", ha="center", va="bottom", fontsize=9.5)
    ax.set_title("Perbandingan Suku Bunga Bulanan dan Efektif Tahunan per Tenor", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Tingkat Suku Bunga (%)")
    ax.set_ylim(0, max(annual_rates) * 1.15)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Newton-Raphson Method) Perbandingan Suku Bunga Bulanan dan Tahunan.png", dpi=200)
    plt.close(fig)

    # 4. Total Pembayaran vs Pokok Kredit
    pokok_vals = [float(hasil_per_tenor[t]["pokok_kredit"]) / 1e6 for t in tenors]
    bunga_vals = [
        (float(hasil_per_tenor[t]["cicilan_bulanan"]) * t - float(hasil_per_tenor[t]["pokok_kredit"])) / 1e6
        for t in tenors
    ]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.bar(labels, pokok_vals, color="#2b6cb0", width=0.48, label="Pokok Kredit (Rp 17,93 Juta)")
    ax.bar(labels, bunga_vals, bottom=pokok_vals, color="#e53e3e", width=0.48, label="Total Akumulasi Bunga")
    for i, (pk, bg) in enumerate(zip(pokok_vals, bunga_vals)):
        ax.text(i, pk + bg + 0.5, f"Total: Rp {pk+bg:.2f} Jt", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_title("Komposisi Pokok Kredit dan Total Bunga per Skema Tenor", fontweight="bold")
    ax.set_ylabel("Nilai Nominal (Juta Rupiah)")
    ax.set_ylim(0, max(p + b for p, b in zip(pokok_vals, bunga_vals)) * 1.15)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Newton-Raphson Method) Total Pembayaran vs Pokok Kredit.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Titik masuk utama analisis suku bunga kredit dengan Newton-Raphson."""
    hasil = run_credit_analysis()
    save_visualizations(hasil)
    print(f"\nLaporan CSV tersimpan di: {OUT_DIR}")
    print(f"Visualisasi PNG tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
