import csv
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
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Integral Tentu dan Tak Tentu) Math Library")


def plot_3d_cakram(f, a, b, label_kurva, path, line_color="#1D4ED8", cmap="Blues"):
    fig = plt.figure(figsize=(8.2, 6.8), dpi=150, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    x_vals = np.linspace(a, b, 55)
    theta_vals = np.linspace(0, 2 * math.pi, 65)
    X, Theta = np.meshgrid(x_vals, theta_vals)
    R = np.vectorize(f)(X)
    Y = R * np.cos(Theta)
    Z = R * np.sin(Theta)

    ax.plot_surface(X, Y, Z, cmap=cmap, alpha=0.65, edgecolor="none")
    for xc in np.linspace(a, b, 6):
        rc = f(float(xc))
        ax.plot([xc] * len(theta_vals), rc * np.cos(theta_vals), rc * np.sin(theta_vals), color=line_color, lw=1.1, alpha=0.8)

    kx = np.linspace(a, b, 100)
    ky = [f(float(v)) for v in kx]
    ax.plot(kx, ky, np.zeros_like(kx), color="#DC2626", lw=2.2, label=f"Kurva {label_kurva}")
    ax.plot([a - 0.15 * (b - a), b + 0.15 * (b - a)], [0, 0], [0, 0], "k--", lw=1.3, label="Sumbu-X")

    max_r = max(abs(v) for v in ky) or 1.0
    ax.set_xlim(a - 0.15 * (b - a), b + 0.15 * (b - a))
    ax.set_ylim(-max_r, max_r)
    ax.set_zlim(-max_r, max_r)
    ax.set_xlabel("X (Sumbu Rotasi)")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(f"Benda Putar 3D - Metode Cakram ({label_kurva})", fontweight="bold", fontsize=11)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_3d_kulit(f, a, b, label_kurva, path, line_color="#15803D", cmap="Greens"):
    fig = plt.figure(figsize=(8.2, 6.8), dpi=150, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    r_vals = np.linspace(a, b, 55)
    theta_vals = np.linspace(0, 2 * math.pi, 65)
    R, Theta = np.meshgrid(r_vals, theta_vals)
    X = R * np.cos(Theta)
    Y = R * np.sin(Theta)
    Z = np.vectorize(f)(R)

    ax.plot_surface(X, Y, Z, cmap=cmap, alpha=0.65, edgecolor="none")
    for rc in np.linspace(a, b, 6):
        h = f(float(rc))
        ax.plot(rc * np.cos(theta_vals), rc * np.sin(theta_vals), np.full_like(theta_vals, h), color=line_color, lw=1.0, alpha=0.8)

    kx = np.linspace(a, b, 100)
    kz = [f(float(v)) for v in kx]
    ax.plot(kx, np.zeros_like(kx), kz, color="#DC2626", lw=2.2, label=f"Kurva {label_kurva}")
    max_z = max(kz) or 1.0
    ax.plot([0, 0], [0, 0], [0, max_z * 1.15], "k--", lw=1.3, label="Sumbu-Y (Tinggi)")

    max_r = max(abs(b), max_z)
    ax.set_xlim(-max_r, max_r)
    ax.set_ylim(-max_r, max_r)
    ax.set_zlim(0, max_z * 1.2)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z (Tinggi)")
    ax.set_title(f"Benda Putar 3D - Metode Kulit Tabung ({label_kurva})", fontweight="bold", fontsize=11)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_perbandingan_volume(ringkasan, path):
    labels = [f"{r['kasus']}\n({r['metode']})" for r in ringkasan]
    eksak = [r["eksak"] for r in ringkasan]
    simpson = [r["numerik_simpson"] for r in ringkasan]

    idx = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=150)
    b1 = ax.bar(idx - w / 2, eksak, w, label="Volume Analitik Eksak", color="#3B82F6", edgecolor="#1E3A8A")
    b2 = ax.bar(idx + w / 2, simpson, w, label="Volume Numerik (Simpson)", color="#10B981", edgecolor="#064E3B")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(idx)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Volume (satuan^3)")
    ax.set_title("Perbandingan Volume Benda Putar Analitik vs Numerik Simpson", fontweight="bold", fontsize=11)
    ax.set_ylim(0, max(eksak) * 1.15)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_antiturunan_polinomial(path):
    # f(x) = 3x^2 - 2x + 1 -> F(x) = x^3 - x^2 + x pada [0, 3]
    koef = [1.0, -2.0, 3.0]
    anti = math_lib.antiturunan_polinomial(koef)
    xs = np.linspace(0.0, 3.0, 200)
    ys = [math_lib.evaluasi_polinomial(koef, float(x)) for x in xs]
    Fs = [math_lib.evaluasi_polinomial(anti, float(x)) for x in xs]

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    ax.plot(xs, ys, color="#2563EB", lw=2.2, label="f(x) = 3x^2 - 2x + 1")
    ax.fill_between(xs, 0, ys, color="#93C5FD", alpha=0.45, label=f"Luas Integral [0,3] = {math_lib.integral_tentu_polinomial(koef, 0, 3):.1f}")
    ax.plot(xs, Fs, color="#DC2626", lw=2.0, linestyle="--", label="Antiturunan F(x) = x^3 - x^2 + x")
    ax.set_title("Ilustrasi Integral Tak Tentu (Antiturunan) dan Integral Tentu", fontweight="bold", fontsize=11)
    ax.set_xlabel("x")
    ax.set_ylabel("Nilai Fungsi")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_konvergensi_metode(path):
    f = lambda x: x ** 2
    eksak = 9.0
    n_list = [4, 8, 16, 32, 64, 128, 256]
    err_kiri = [abs(math_lib.jumlah_riemann_kiri(f, 0.0, 3.0, n) - eksak) for n in n_list]
    err_kanan = [abs(math_lib.jumlah_riemann_kanan(f, 0.0, 3.0, n) - eksak) for n in n_list]
    err_simp = [max(abs(math_lib.integral_simpson(f, 0.0, 3.0, n) - eksak), 1e-15) for n in n_list]

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    ax.loglog(n_list, err_kiri, "o-", label="Riemann Kiri", color="#F59E0B")
    ax.loglog(n_list, err_kanan, "s--", label="Riemann Kanan", color="#EF4444")
    ax.loglog(n_list, err_simp, "^-", label="Simpson Komposit", color="#10B981")
    ax.set_title("Konvergensi Galat Integral Tentu f(x) = x^2 pada [0, 3]", fontweight="bold", fontsize=11)
    ax.set_xlabel("Jumlah Pias (n)")
    ax.set_ylabel("Galat Absolut (Skala Log)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    kasus = [
        ("Parabola", "y = x^2", lambda x: x ** 2, 0.0, 2.0, (32.0 / 5.0) * math.pi, 8.0 * math.pi, ("#1D4ED8", "Blues"), ("#15803D", "Greens")),
        ("Linear", "y = 2x + 1", lambda x: 2 * x + 1, 0.0, 3.0, 57.0 * math.pi, 45.0 * math.pi, ("#7E22CE", "Purples"), ("#C2410C", "Oranges")),
        ("Sinus", "y = sin(x)", math.sin, 0.0, math.pi, (math.pi ** 2) / 2.0, 2.0 * (math.pi ** 2), ("#B91C1C", "Reds"), ("#0F766E", "YlGnBu")),
    ]

    ringkasan = []
    for nama, label, f, a, b, ex_cakram, ex_kulit, w_cakram, w_kulit in kasus:
        num_cakram = math_lib.volume_cakram(f, a, b, 2000)
        num_kulit = math_lib.volume_kulit_tabung(f, a, b, 2000)

        plot_3d_cakram(f, a, b, label, VIS_DIR / f"VISUALISASI - (Integral Tentu dan Tak Tentu) Kasus {nama} Cakram 3D.png", w_cakram[0], w_cakram[1])
        plot_3d_kulit(f, a, b, label, VIS_DIR / f"VISUALISASI - (Integral Tentu dan Tak Tentu) Kasus {nama} Kulit Tabung 3D.png", w_kulit[0], w_kulit[1])

        ringkasan.append({"kasus": nama, "kurva": label, "metode": "Cakram", "eksak": ex_cakram, "numerik_simpson": num_cakram, "galat_persen": math_lib.galat_relatif_persen(num_cakram, ex_cakram)})
        ringkasan.append({"kasus": nama, "kurva": label, "metode": "Kulit Tabung", "eksak": ex_kulit, "numerik_simpson": num_kulit, "galat_persen": math_lib.galat_relatif_persen(num_kulit, ex_kulit)})

    plot_perbandingan_volume(ringkasan, VIS_DIR / "VISUALISASI - (Integral Tentu dan Tak Tentu) Perbandingan Volume Benda Putar.png")
    plot_antiturunan_polinomial(VIS_DIR / "VISUALISASI - (Integral Tentu dan Tak Tentu) Integral Tentu dan Antiturunan Polinomial.png")
    plot_konvergensi_metode(VIS_DIR / "VISUALISASI - (Integral Tentu dan Tak Tentu) Konvergensi Simpson vs Riemann.png")

    csv_path = OUT_DIR / "DATA - (Integral Tentu dan Tak Tentu) Ringkasan Volume Benda Putar.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Kasus", "Kurva", "Metode", "Volume Eksak", "Volume Numerik Simpson", "Galat Relatif (%)"])
        for r in ringkasan:
            writer.writerow([r["kasus"], r["kurva"], r["metode"], f"{r['eksak']:.6f}", f"{r['numerik_simpson']:.6f}", f"{r['galat_persen']:.6e}"])

    print("SIMULASI INTEGRAL TENTU, TAK TENTU, DAN VOLUME BENDA PUTAR")
    for r in ringkasan:
        print(f"{r['kasus']:8s} | {r['metode']:12s} | eksak={r['eksak']:.4f} | simpson={r['numerik_simpson']:.4f}")
    print(f"Data tersimpan di: {csv_path}")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
