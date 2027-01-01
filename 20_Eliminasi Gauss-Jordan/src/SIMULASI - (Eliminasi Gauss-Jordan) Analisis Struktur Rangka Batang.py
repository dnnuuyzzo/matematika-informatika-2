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

math_lib = importlib.import_module("LIBRARY - (Eliminasi Gauss-Jordan) Math Library")


def plot_struktur_rangka(f1, f2, f3, h1, v1, v3, path):
    n1 = np.array([0.0, 0.0])
    n3 = np.array([3.0, 0.0])
    n2 = np.array([0.75, 1.299])

    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=150)
    for a, b in [(n1, n2), (n2, n3), (n1, n3)]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#111827", lw=3.0)

    ax.plot([n1[0] - 0.15, n1[0] + 0.15, n1[0], n1[0] - 0.15], [n1[1] - 0.25, n1[1] - 0.25, n1[1], n1[1] - 0.25], color="#EA580C", lw=2.5)
    ax.plot(n3[0], n3[1] - 0.12, "o", markersize=11, color="#DC2626", fillstyle="none", markeredgewidth=2)
    ax.plot([n3[0] - 0.25, n3[0] + 0.25], [n3[1] - 0.25, n3[1] - 0.25], color="#DC2626", lw=2.5)
    ax.plot([n1[0], n2[0], n3[0]], [n1[1], n2[1], n3[1]], "o", markersize=11, color="#1D4ED8")

    for idx, pt in enumerate([n1, n2, n3], 1):
        ax.text(pt[0] - 0.06, pt[1] + 0.11, f"N{idx}", fontsize=11, fontweight="bold", color="#1E3A8A")

    ax.annotate("Beban = 2 Ton", xy=n2, xytext=(n2[0] - 1.0, n2[1] + 0.05), arrowprops=dict(facecolor="#111827", shrink=0.08, width=2, headwidth=8), fontsize=10, fontweight="bold")
    ax.annotate("", xy=n1, xytext=(n1[0] - 0.75, n1[1]), arrowprops=dict(facecolor="#DC2626", shrink=0.05, width=1.8, headwidth=7))
    ax.text(n1[0] - 1.15, n1[1] - 0.22, f"H1 = {h1:.2f} Ton", color="#B91C1C", fontsize=9, fontweight="bold")
    ax.annotate("", xy=n1, xytext=(n1[0], n1[1] - 0.55), arrowprops=dict(facecolor="#DC2626", shrink=0.05, width=1.8, headwidth=7))
    ax.text(n1[0] + 0.12, n1[1] - 0.48, f"V1 = {v1:.3f} Ton", color="#B91C1C", fontsize=9, fontweight="bold")
    ax.annotate("", xy=(n3[0], n3[1] + 0.55), xytext=n3, arrowprops=dict(facecolor="#15803D", shrink=0.05, width=1.8, headwidth=7))
    ax.text(n3[0] + 0.1, n3[1] + 0.35, f"V3 = {v3:.3f} Ton", color="#15803D", fontsize=9, fontweight="bold")

    ax.text((n1[0] + n2[0]) / 2 - 0.55, (n1[1] + n2[1]) / 2 + 0.12, f"F1 = {f1:+.3f} Ton", color="#15803D", fontsize=10, fontweight="bold")
    ax.text((n2[0] + n3[0]) / 2 + 0.12, (n2[1] + n3[1]) / 2 + 0.12, f"F2 = {f2:+.3f} Ton", color="#B91C1C", fontsize=10, fontweight="bold")
    ax.text((n1[0] + n3[0]) / 2, (n1[1] + n3[1]) / 2 - 0.35, f"F3 = {f3:+.3f} Ton", color="#15803D", fontsize=10, fontweight="bold", ha="center")

    ax.set_xlim(-1.4, 4.0)
    ax.set_ylim(-0.9, 2.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_title("Diagram Benda Bebas Struktur Rangka Batang Segitiga", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_gaya_batang(labels, values, path):
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=150)
    colors = ["#16A34A" if v >= 0 else "#DC2626" for v in values]
    bars = ax.bar(labels, values, color=colors, edgecolor="#111827")
    for bar, val in zip(bars, values):
        offset = 0.08 if val >= 0 else -0.14
        ax.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:.3f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=8.5, fontweight="bold")
    ax.axhline(0, color="#111827", lw=0.9)
    ax.set_ylim(min(values) - 0.5, max(values) + 0.5)
    ax.set_ylabel("Gaya (Ton)")
    ax.set_title("Distribusi Gaya Batang dan Reaksi Tumpuan (Gauss-Jordan)", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_rref_heatmap(m_rref, path):
    arr = np.array(m_rref, dtype=float)
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=150)
    im = ax.imshow(arr, cmap="coolwarm", aspect="auto")
    fig.colorbar(im, ax=ax, shrink=0.85)
    for r in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            ax.text(c, r, f"{arr[r, c]:.2f}", ha="center", va="center", fontsize=8, fontweight="bold", color="#111827")
    ax.set_xticks(range(arr.shape[1]))
    ax.set_xticklabels(["F1", "F2", "F3", "H1", "V1", "V3", "B"])
    ax.set_yticks(range(arr.shape[0]))
    ax.set_yticklabels([f"Pers {i + 1}" for i in range(arr.shape[0])])
    ax.set_title("Matriks Akhir Eselon Baris Tereduksi (RREF)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    rad60, rad30 = math.radians(60), math.radians(30)
    cos60, sin60 = math.cos(rad60), math.sin(rad60)
    cos30, sin30 = math.cos(rad30), math.sin(rad30)

    A = [
        [cos60, 0.0, 1.0, 1.0, 0.0, 0.0],
        [sin60, 0.0, 0.0, 0.0, 1.0, 0.0],
        [-sin30, sin60, 0.0, 0.0, 0.0, 0.0],
        [-cos30, -cos60, 0.0, 0.0, 0.0, 0.0],
        [0.0, -cos30, -1.0, 0.0, 0.0, 0.0],
        [0.0, sin30, 0.0, 0.0, 0.0, 1.0],
    ]
    b = [0.0, 0.0, -2.0, 0.0, 0.0, 0.0]

    sol, m_rref, _ = math_lib.selesaikan_spl(A, b)
    residu = math_lib.cek_residu(A, b, sol)
    f1, f2, f3, h1, v1, v3 = sol

    plot_struktur_rangka(f1, f2, f3, h1, v1, v3, VIS_DIR / "VISUALISASI - (Eliminasi Gauss-Jordan) Diagram Struktur Rangka Batang.png")
    plot_gaya_batang(["F1 (1-2)", "F2 (2-3)", "F3 (1-3)", "H1", "V1", "V3"], sol, VIS_DIR / "VISUALISASI - (Eliminasi Gauss-Jordan) Distribusi Gaya Batang.png")
    plot_rref_heatmap(m_rref, VIS_DIR / "VISUALISASI - (Eliminasi Gauss-Jordan) Matriks RREF Rangka Batang.png")

    csv_path = OUT_DIR / "DATA - (Eliminasi Gauss-Jordan) Gaya Batang Rangka Segitiga.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Komponen", "Nilai (Ton)", "Keterangan"])
        labels = ["F1 (Batang 1-2)", "F2 (Batang 2-3)", "F3 (Batang 1-3)", "H1 (Reaksi Horiz N1)", "V1 (Reaksi Vert N1)", "V3 (Reaksi Vert N3)"]
        for lbl, val in zip(labels, sol):
            ket = "Tarik / Positif" if val > 0 else "Tekan / Negatif"
            writer.writerow([lbl, f"{val:.6f}", ket])

    print("SIMULASI ELIMINASI GAUSS-JORDAN STRUKTUR RANGKA BATANG")
    print(f"F1={f1:.4f}, F2={f2:.4f}, F3={f3:.4f}, H1={h1:.4f}, V1={v1:.4f}, V3={v3:.4f} | Residu={residu:.2e}")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
