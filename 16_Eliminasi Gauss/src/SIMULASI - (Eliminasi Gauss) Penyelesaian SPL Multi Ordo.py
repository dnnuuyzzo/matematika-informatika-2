import csv
import importlib
import json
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

math_lib = importlib.import_module("LIBRARY - (Eliminasi Gauss) Math Library")


def plot_heatmap(matrix, title, path, cmap="YlGnBu"):
    arr = np.array(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=150)
    im = ax.imshow(arr, cmap=cmap, aspect="auto")
    fig.colorbar(im, ax=ax, shrink=0.85)
    vmin, vmax = float(arr.min()), float(arr.max())
    mid = (vmin + vmax) / 2.0
    for r in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            val = arr[r, c]
            text_color = "white" if val > mid else "#111827"
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8, fontweight="bold")
    cols = [f"x{i + 1}" for i in range(arr.shape[1] - 1)] + ["b"]
    ax.set_xticks(range(arr.shape[1]))
    ax.set_xticklabels(cols, fontsize=9)
    ax.set_yticks(range(arr.shape[0]))
    ax.set_yticklabels([f"B{i + 1}" for i in range(arr.shape[0])], fontsize=9)
    ax.set_title(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_solution_bar(solution, labels, ordo, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    bars = ax.bar(labels, solution, color="#2563EB", edgecolor="#1E3A8A", linewidth=1.0)
    for bar, val in zip(bars, solution):
        offset = 0.03 * (max(abs(v) for v in solution) or 1.0)
        y_pos = val + offset if val >= 0 else val - offset
        va = "bottom" if val >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{val:.3f}", ha="center", va=va, fontsize=8.5, fontweight="bold")
    ax.axhline(0, color="#374151", linewidth=0.8)
    ax.set_title(f"Solusi SPL Ordo {ordo}x{ordo}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Variabel")
    ax.set_ylabel("Nilai")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_residual_summary(ordos, residu_list, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=150)
    vals = [max(r, 1e-16) for r in residu_list]
    ax.bar([f"{o}x{o}" for o in ordos], vals, color="#059669", edgecolor="#064E3B")
    ax.set_yscale("log")
    ax.set_title("Perbandingan Residu Maksimum |Ax - b| Multi Ordo", fontsize=11, fontweight="bold")
    ax.set_xlabel("Ordo Sistem")
    ax.set_ylabel("Residu Maksimum (Skala Log)")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    skenario = [
        {"ordo": 3, "A": [[1, 1, 1], [2, 3, 1], [1, 2, 3]], "b": [6, 14, 14], "labels": ["x1", "x2", "x3"]},
        {"ordo": 4, "A": [[1, 1, 1, 1], [2, 1, -1, 3], [3, 2, 2, -1], [1, 2, 1, 2]], "b": [2, 1, 8, 3], "labels": ["x1", "x2", "x3", "x4"]},
        {"ordo": 5, "A": [[1, 1, 1, 1, 1], [2, 1, -1, 2, -1], [1, 2, 1, -1, 2], [-1, 1, 2, 1, 1], [2, 3, -1, 1, 2]], "b": [5, 12, 0, 0, 11], "labels": ["x1", "x2", "x3", "x4", "x5"]},
        {"ordo": 6, "A": [[1, 1, 1, 1, 1, 1], [2, -1, 1, 3, -1, 1], [1, 2, -1, 1, 2, -1], [-1, 1, 3, 1, -1, 2], [2, 3, -1, 2, 1, -1], [1, 1, -2, -1, 1, 2]], "b": [3, 0, 5, -3, 2, -5], "labels": ["x1", "x2", "x3", "x4", "x5", "x6"]},
    ]

    hasil_semua = []
    for s in skenario:
        ordo = s["ordo"]
        solusi, aug_awal, eselon, riwayat = math_lib.selesaikan_spl(s["A"], s["b"])
        residu = math_lib.cek_residu(s["A"], s["b"], solusi)
        det = math_lib.determinan(s["A"])

        plot_heatmap(aug_awal, f"Matriks Augmented Awal - Ordo {ordo}x{ordo}", VIS_DIR / f"VISUALISASI - (Eliminasi Gauss) Ordo {ordo} Matriks Awal.png")
        plot_heatmap(eselon, f"Matriks Eselon Baris - Ordo {ordo}x{ordo}", VIS_DIR / f"VISUALISASI - (Eliminasi Gauss) Ordo {ordo} Eselon Baris.png")
        plot_solution_bar(solusi, s["labels"], ordo, VIS_DIR / f"VISUALISASI - (Eliminasi Gauss) Ordo {ordo} Solusi.png")

        hasil_semua.append({
            "ordo": ordo,
            "solusi": [round(x, 6) for x in solusi],
            "determinan": round(det, 6),
            "residu": residu,
            "riwayat_obe": riwayat,
            "matriks_augmented_awal": aug_awal,
            "matriks_eselon_baris": eselon,
        })

    plot_residual_summary([h["ordo"] for h in hasil_semua], [h["residu"] for h in hasil_semua], VIS_DIR / "VISUALISASI - (Eliminasi Gauss) Perbandingan Residu Multi Ordo.png")

    csv_path = OUT_DIR / "DATA - (Eliminasi Gauss) Hasil Perhitungan SPL.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Ordo", "Determinan", "Residu", "Solusi"])
        for h in hasil_semua:
            writer.writerow([f"{h['ordo']}x{h['ordo']}", h["determinan"], f"{h['residu']:.3e}", json.dumps(h["solusi"])])

    json_path = OUT_DIR / "DATA - (Eliminasi Gauss) Hasil Perhitungan SPL.json"
    json_path.write_text(json.dumps(hasil_semua, indent=2, ensure_ascii=False), encoding="utf-8")

    print("SIMULASI ELIMINASI GAUSS MULTI ORDO")
    for h in hasil_semua:
        print(f"Ordo {h['ordo']}x{h['ordo']} | det={h['determinan']} | residu={h['residu']:.2e} | x={h['solusi']}")
    print(f"Output data di: {OUT_DIR}")
    print(f"Visualisasi di: {VIS_DIR}")


if __name__ == "__main__":
    main()
