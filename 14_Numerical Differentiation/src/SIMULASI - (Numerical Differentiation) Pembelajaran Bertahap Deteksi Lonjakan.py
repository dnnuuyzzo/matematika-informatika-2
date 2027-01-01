import importlib
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

nd = importlib.import_module("LIBRARY - (Numerical Differentiation) Math Library")


def deteksi_lonjakan(turunan: list[float], pengali_sigma: float = 2.0):
    valid = [x for x in turunan if x is not None and x == x]
    if not valid:
        return [False] * len(turunan), 0.0
    mu = nd.hitung_mean(valid)
    sigma = nd.hitung_std(valid, sample=False)
    thresh = pengali_sigma * sigma
    return [abs(x - mu) > thresh if (x is not None and x == x) else False for x in turunan], thresh


def buat_data_simulasi(jumlah_menit: int = 600, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    data = []
    for t in range(jumlah_menit):
        val = max(0.0, 2.0 + rng.uniform(-0.5, 0.5))
        if t in (80, 81, 200, 201, 202, 350, 480, 481):
            val += rng.uniform(18.0, 35.0)
        elif t in (140, 290, 420):
            val += rng.uniform(12.0, 22.0)
        data.append(round(val, 2))
    for idx in (25, 110, 305, 450):
        data[idx] = None
    return data


def main() -> None:
    print("SIMULASI DETEKSI LONJAKAN DAYA LISTRIK (DIFERENSIASI NUMERIK)")
    daya_contoh = [4.216, 5.360, 5.374, 5.380, 12.500, 5.400]
    print("Selisih Maju Contoh:", [round(v, 3) for v in nd.diff_forward(daya_contoh, dt=1.0)])

    x0, eksak = 3.0, 6.0
    hs = [1.0, 0.5, 0.1, 0.01, 0.001]
    galats = [abs(eksak - (((x0 + h) ** 2 - x0 ** 2) / h)) for h in hs]

    data_kotor = buat_data_simulasi()
    data_bersih = nd.imputasi_mean(data_kotor)
    turunan = nd.diff_forward(data_bersih, dt=1.0)
    mask, thresh = deteksi_lonjakan(turunan, 2.0)
    lonjakan_idx = [i for i, m in enumerate(mask) if m]
    print(f"Threshold 2*sigma = {thresh:.3f} | Total lonjakan terdeteksi = {len(lonjakan_idx)}")

    fig1, ax1 = plt.subplots(figsize=(8.5, 4.5))
    ax1.plot(hs, galats, marker="o", color="tab:red", linewidth=2)
    ax1.set_yscale("log")
    ax1.set_xscale("log")
    ax1.set_title("Galat Trunkasi Selisih Maju terhadap Ukuran Langkah h", fontweight="bold")
    ax1.set_xlabel("Ukuran Langkah h (skala log)")
    ax1.set_ylabel("Galat Absolut (skala log)")
    ax1.grid(True, which="both", alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Numerical Differentiation) Simulasi Galat Trunkasi.png", dpi=150)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(9, 4.5))
    ax2.plot(data_bersih, color="tab:blue", linewidth=1, label="Daya (kW)")
    ax2.scatter(lonjakan_idx, [data_bersih[i] for i in lonjakan_idx], color="tab:red", zorder=5, label="Lonjakan Terdeteksi")
    ax2.set_title("Simulasi Konsumsi Daya Listrik dan Deteksi Lonjakan", fontweight="bold")
    ax2.set_xlabel("Menit ke-")
    ax2.set_ylabel("Daya (kW)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Numerical Differentiation) Simulasi Data dan Lonjakan.png", dpi=150)
    plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(9, 4.5))
    ax3.plot(turunan, color="tab:green", linewidth=1, label="Turunan dP/dt (Selisih Maju)")
    ax3.axhline(thresh, color="tab:orange", linestyle="--", label=f"Threshold = ±{thresh:.2f}")
    ax3.axhline(-thresh, color="tab:orange", linestyle="--")
    ax3.set_title("Turunan Numerik dengan Ambang Batas Deteksi 2-Sigma", fontweight="bold")
    ax3.set_xlabel("Menit ke-")
    ax3.set_ylabel("Turunan (kW/menit)")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(VIS_DIR / "VISUALISASI - (Numerical Differentiation) Simulasi Turunan dan Threshold.png", dpi=150)
    plt.close(fig3)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
