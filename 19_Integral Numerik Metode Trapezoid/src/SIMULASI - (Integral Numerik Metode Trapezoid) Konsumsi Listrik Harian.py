import csv
import importlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Integral Numerik Metode Trapezoid) Math Library")


def plot_kurva_trapesium(waktu, daya, rincian, total, path):
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    ax.plot(waktu, daya, "o-", color="#1D4ED8", lw=2.3, markersize=7, label="Daya (kW)")
    for i in range(len(waktu) - 1):
        w0, w1 = waktu[i], waktu[i + 1]
        d0, d1 = daya[i], daya[i + 1]
        ax.fill([w0, w0, w1, w1], [0, d0, d1, 0], facecolor="#93C5FD", edgecolor="#1E40AF", alpha=0.45)
        ax.text((w0 + w1) / 2, (d0 + d1) / 4, f"{rincian[i]:.1f} kWh", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1E3A8A", bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_xlim(-1, 25)
    ax.set_ylim(0, 3.0)
    ax.set_xticks(waktu)
    ax.set_xticklabels([f"{t:02d}:00" for t in waktu])
    ax.set_xlabel("Waktu (Jam)")
    ax.set_ylabel("Daya (kW)")
    ax.set_title(f"Kurva Daya Listrik Harian dan Arsiran Trapesium (Total = {total:.1f} kWh)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_batang_interval(labels, rincian, path):
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=150)
    bars = ax.bar(labels, rincian, color="#38BDF8", edgecolor="#0369A1")
    for bar, val in zip(bars, rincian):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.1, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Interval Waktu")
    ax.set_ylabel("Energi (kWh)")
    ax.set_title("Energi Konsumsi Listrik per Interval 4 Jam", fontweight="bold")
    ax.set_ylim(0, max(rincian) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_energi_kumulatif(waktu, kumulatif, path):
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=150)
    ax.plot(waktu, kumulatif, "o-", color="#059669", lw=2.3, markersize=7)
    for w, k in zip(waktu, kumulatif):
        ax.annotate(f"{k:.1f}", xy=(w, k), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xlim(-1, 25)
    ax.set_ylim(0, max(kumulatif) * 1.15)
    ax.set_xticks(waktu)
    ax.set_xticklabels([f"{t:02d}:00" for t in waktu])
    ax.set_xlabel("Waktu (Jam)")
    ax.set_ylabel("Energi Kumulatif (kWh)")
    ax.set_title("Kurva Energi Listrik Kumulatif Harian", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_perbandingan_metode(labels, kiri, trap, kanan, path):
    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=150)
    x_pos = list(range(len(labels)))
    ax.bar([x - 0.25 for x in x_pos], kiri, width=0.25, label="Riemann Kiri", color="#F59E0B")
    ax.bar(x_pos, trap, width=0.25, label="Metode Trapezoid", color="#38BDF8")
    ax.bar([x + 0.25 for x in x_pos], kanan, width=0.25, label="Riemann Kanan", color="#10B981")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_xlabel("Interval Waktu")
    ax.set_ylabel("Energi (kWh)")
    ax.set_title("Perbandingan Metode Trapezoid dan Riemann per Interval", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    waktu = [0, 4, 8, 12, 16, 20, 24]
    daya = [0.8, 0.9, 1.0, 2.5, 0.6, 1.0, 0.8]
    labels = [f"{waktu[i]:02d}:00-{waktu[i + 1]:02d}:00" for i in range(len(waktu) - 1)]

    total_energi, rincian = math_lib.TrapezoidIntegrator.integrate_intervals(waktu, daya)
    kumulatif = math_lib.energi_kumulatif(rincian)
    kiri, kanan = math_lib.perbandingan_riemann_diskret(waktu, daya)

    csv_path = OUT_DIR / "DATA - (Integral Numerik Metode Trapezoid) Konsumsi Listrik Harian.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Interval Waktu", "Daya Awal (kW)", "Daya Akhir (kW)", "Energi (kWh)"])
        for i, lbl in enumerate(labels):
            writer.writerow([lbl, f"{daya[i]:.1f}", f"{daya[i + 1]:.1f}", f"{rincian[i]:.2f}"])
        writer.writerow(["TOTAL", "", "", f"{total_energi:.2f}"])

    json_path = OUT_DIR / "DATA - (Integral Numerik Metode Trapezoid) Konsumsi Listrik Harian.json"
    json_path.write_text(json.dumps({
        "interval": labels,
        "daya_awal": daya[:-1],
        "daya_akhir": daya[1:],
        "energi_per_interval": rincian,
        "total_energi_kwh": total_energi,
        "kumulatif": kumulatif,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_kurva_trapesium(waktu, daya, rincian, total_energi, VIS_DIR / "VISUALISASI - (Integral Numerik Metode Trapezoid) Kurva Daya dan Arsiran Trapesium.png")
    plot_batang_interval(labels, rincian, VIS_DIR / "VISUALISASI - (Integral Numerik Metode Trapezoid) Energi per Interval Waktu.png")
    plot_energi_kumulatif(waktu, kumulatif, VIS_DIR / "VISUALISASI - (Integral Numerik Metode Trapezoid) Kurva Energi Kumulatif Harian.png")
    plot_perbandingan_metode(labels, kiri, rincian, kanan, VIS_DIR / "VISUALISASI - (Integral Numerik Metode Trapezoid) Perbandingan Trapezoid vs Riemann.png")

    print("SIMULASI INTEGRAL NUMERIK METODE TRAPEZOID")
    print(f"Total konsumsi energi harian: {total_energi:.2f} kWh")
    print(f"Data tersimpan di: {csv_path} dan {json_path}")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
