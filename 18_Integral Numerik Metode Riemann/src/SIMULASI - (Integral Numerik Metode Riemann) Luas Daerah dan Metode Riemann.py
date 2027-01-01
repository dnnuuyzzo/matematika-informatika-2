import csv
import importlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Integral Numerik Metode Riemann) Math Library")


def plot_daerah_a(x_a, y_a, luas_a, path):
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.plot(x_a, y_a, "o-", color="#1D4ED8", lw=2.2, label="Batas Kurva f(x)")
    for i in range(len(x_a) - 1):
        ax.fill([x_a[i], x_a[i], x_a[i + 1], x_a[i + 1]], [0, y_a[i], y_a[i + 1], 0], facecolor="#BFDBFE", edgecolor="#1E3A8A", alpha=0.6)
    ax.set_xlim(-0.4, 8.8)
    ax.set_ylim(0, 7.8)
    ax.set_xlabel("Titik Batas Pias x (cm)")
    ax.set_ylabel("Tinggi Pias f(x) (cm)")
    ax.set_title(f"Visualisasi Pias Luas Daerah A (Total = {luas_a:.4f} cm^2)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_daerah_b(x_b, y_b1, y_b2, y_b3, y_b4, total_b, path):
    fig, ax = plt.subplots(figsize=(8.8, 7.2), dpi=150)
    neg_x = [-v for v in x_b]
    ax.plot(x_b, y_b1, color="#15803D", lw=2.2, label="Kuadran I (B1)")
    ax.fill_between(x_b, 0, y_b1, color="#BBF7D0", alpha=0.7)
    ax.plot(neg_x, y_b4, color="#1D4ED8", lw=2.2, label="Kuadran II (B4)")
    ax.fill_between(neg_x, 0, y_b4, color="#BFDBFE", alpha=0.7)
    ax.plot(neg_x, [-v for v in y_b3], color="#B91C1C", lw=2.2, label="Kuadran III (B3)")
    ax.fill_between(neg_x, 0, [-v for v in y_b3], color="#FECACA", alpha=0.7)
    ax.plot(x_b, [-v for v in y_b2], color="#B45309", lw=2.2, label="Kuadran IV (B2)")
    ax.fill_between(x_b, 0, [-v for v in y_b2], color="#FDE68A", alpha=0.7)
    ax.axhline(0, color="black", lw=1.2)
    ax.axvline(0, color="black", lw=1.2)
    ax.set_xlim(-8.2, 8.2)
    ax.set_ylim(-4.8, 4.8)
    ax.set_xlabel("Lebar Penampang X (cm)")
    ax.set_ylabel("Tinggi Penampang Y (cm)")
    ax.set_title(f"Profil Luas Daerah B Empat Kuadran (Total = {total_b:.5f} cm^2)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_perbandingan_riemann(path):
    f = lambda x: x ** 2
    a, b, n = 0.0, 3.0, 8
    eksak = 9.0
    kiri = math_lib.riemann_kiri(f, a, b, n)
    tengah = math_lib.riemann_tengah(f, a, b, n)
    kanan = math_lib.riemann_kanan(f, a, b, n)
    trap = math_lib.trapesium_komposit(f, a, b, n)

    labels = ["Riemann Kiri", "Riemann Tengah", "Riemann Kanan", "Trapesium", "Eksak"]
    vals = [kiri, tengah, kanan, trap, eksak]
    colors = ["#F59E0B", "#10B981", "#EF4444", "#3B82F6", "#1F2937"]

    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=150)
    bars = ax.bar(labels, vals, color=colors, edgecolor="#111827")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.15, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Luas Daerah")
    ax.set_title("Perbandingan Aproksimasi Integral x^2 pada [0, 3] (n = 8)", fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_konvergensi_pias(path):
    f = lambda x: x ** 2
    eksak = 9.0
    n_vals = [4, 8, 16, 32, 64, 128, 256]
    err_kiri = [math_lib.hitung_galat(eksak, math_lib.riemann_kiri(f, 0.0, 3.0, n)) for n in n_vals]
    err_kanan = [math_lib.hitung_galat(eksak, math_lib.riemann_kanan(f, 0.0, 3.0, n)) for n in n_vals]
    err_tengah = [math_lib.hitung_galat(eksak, math_lib.riemann_tengah(f, 0.0, 3.0, n)) for n in n_vals]

    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=150)
    ax.loglog(n_vals, err_kiri, "o-", label="Riemann Kiri", color="#F59E0B")
    ax.loglog(n_vals, err_kanan, "s--", label="Riemann Kanan", color="#EF4444")
    ax.loglog(n_vals, err_tengah, "^-", label="Riemann Tengah", color="#10B981")
    ax.set_xlabel("Jumlah Pias (n)")
    ax.set_ylabel("Galat Absolut (Skala Log)")
    ax.set_title("Konvergensi Galat Jumlah Riemann Terhadap Jumlah Pias", fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    x_a = [0.0, 0.83, 1.66, 2.49, 3.32, 4.15, 4.98, 5.81, 6.64, 7.47, 8.3]
    y_a = [1.3, 1.6, 1.9, 3.5, 3.2, 4.1, 4.3, 5.4, 5.1, 5.7, 6.8]
    luas_a = math_lib.hitung_luas_trapesium_diskret(y_a, 0.83)
    plot_daerah_a(x_a, y_a, luas_a, VIS_DIR / "VISUALISASI - (Integral Numerik Metode Riemann) Daerah A Tidak Beraturan.png")

    x_b = [0.0, 0.9125, 1.825, 2.7375, 3.65, 4.5625, 5.475, 6.3875, 7.3]
    y_b1 = [3.8, 3.2, 2.6, 2.2, 1.9, 1.6, 1.2, 0.9, 0.6]
    y_b2 = [4.1, 3.8, 3.2, 2.5, 1.9, 1.2, 0.9, 0.6, 0.3]
    y_b3 = [4.1, 3.8, 3.1, 2.6, 1.9, 1.2, 1.0, 0.7, 0.4]
    y_b4 = [3.8, 3.2, 2.5, 2.2, 1.9, 1.6, 1.2, 1.9, 1.7]
    h_b = 0.9125
    b1 = math_lib.hitung_luas_trapesium_diskret(y_b1, h_b)
    b2 = math_lib.hitung_luas_trapesium_diskret(y_b2, h_b)
    b3 = math_lib.hitung_luas_trapesium_diskret(y_b3, h_b)
    b4 = math_lib.hitung_luas_trapesium_diskret(y_b4, h_b)
    total_b = b1 + b2 + b3 + b4
    plot_daerah_b(x_b, y_b1, y_b2, y_b3, y_b4, total_b, VIS_DIR / "VISUALISASI - (Integral Numerik Metode Riemann) Daerah B Empat Kuadran.png")

    plot_perbandingan_riemann(VIS_DIR / "VISUALISASI - (Integral Numerik Metode Riemann) Perbandingan Kiri Kanan Tengah.png")
    plot_konvergensi_pias(VIS_DIR / "VISUALISASI - (Integral Numerik Metode Riemann) Konvergensi Galat Pias.png")

    csv_path = OUT_DIR / "DATA - (Integral Numerik Metode Riemann) Hasil Evaluasi Luas dan Pias.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Masalah", "Keterangan", "Nilai Luas"])
        writer.writerow(["Daerah A", "10 pias (h=0.83 cm)", f"{luas_a:.4f}"])
        writer.writerow(["Daerah B1", "Kanan Atas (h=0.9125 cm)", f"{b1:.5f}"])
        writer.writerow(["Daerah B2", "Kanan Bawah (h=0.9125 cm)", f"{b2:.5f}"])
        writer.writerow(["Daerah B3", "Kiri Bawah (h=0.9125 cm)", f"{b3:.5f}"])
        writer.writerow(["Daerah B4", "Kiri Atas (h=0.9125 cm)", f"{b4:.5f}"])
        writer.writerow(["Total Daerah B", "Gabungan 4 kuadran", f"{total_b:.5f}"])

    print("SIMULASI INTEGRAL NUMERIK METODE RIEMANN")
    print(f"Luas Daerah A = {luas_a:.4f} cm^2 | Total Daerah B = {total_b:.5f} cm^2")
    print(f"Data tersimpan di: {csv_path}")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
