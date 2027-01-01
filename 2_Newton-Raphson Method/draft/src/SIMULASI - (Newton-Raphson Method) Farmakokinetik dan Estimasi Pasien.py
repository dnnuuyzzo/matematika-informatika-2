import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

nr = importlib.import_module("LIBRARY - (Newton-Raphson Method) Math Library")

DATA_PASIEN = {
    "Pasien 1 (SUD)": {"D": 80.0, "obs": [(5.00, 1.710), (7.75, 0.920)]},
    "Pasien 2 (HAR)": {"D": 80.0, "obs": [(4.33, 2.410), (7.00, 1.600)]},
    "Pasien 3 (SOF)": {"D": 80.0, "obs": [(1.60, 2.720), (7.75, 2.345)]},
    "Pasien 7 (ROC)": {"D": 80.0, "obs": [(1.82, 1.815), (6.92, 0.915)]},
    "Pasien 8 (DJU)": {"D": 80.0, "obs": [(1.82, 2.000), (6.92, 1.135)]},
}


def simulasi_farmakokinetik() -> None:
    print("SIMULASI MODEL FARMAKOKINETIK SATU KOMPARTEMEN")
    D, V, Cl = 80.0, 20.0, 4.0
    for t in [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0]:
        print(f"t={t:5.1f} jam | C={nr.prediksi_konsentrasi(D, V, Cl, t):.4f} ug/ml")


def demo_akar_1d() -> None:
    print("\nCONTOH AKAR NEWTON-RAPHSON 1D: f(x) = x^3 - 5x + 1")
    root, hist = nr.newton_raphson_root_1d(lambda x: x ** 3 - 5 * x + 1, lambda x: 3 * x ** 2 - 5, 2.0)
    for it, x, fx, x_next in hist:
        print(f"Iter {it:2d} | x_n={x:8.4f} | f(x_n)={fx:8.4f} | x_next={x_next:8.4f}")
    print(f"Akar konvergen: {root:.6f}")

    r_bunga, n_it = nr.annuity_interest_rate_nr(100_000_000.0, 3_321_400.0, 36)
    print(f"Contoh Suku Bunga Kredit (36 bln): r_bulanan={r_bunga * 100:.4f}% ({n_it} iterasi)")


def simulasi_estimasi_pasien() -> None:
    p1 = DATA_PASIEN["Pasien 1 (SUD)"]
    V, Cl, sigma, hist = nr.estimasi_newton_raphson_pasien(p1["obs"], p1["D"])
    print(f"\nEstimasi Pasien 1 (SUD) dalam {len(hist)} iterasi: V={V:.4f} L, Cl={Cl:.4f} L/jam, sigma={sigma:.4f}")

    t_obs = [pt[0] for pt in p1["obs"]]
    y_obs = [pt[1] for pt in p1["obs"]]
    t_curve = [i * 0.2 for i in range(51)]
    y_pred = [nr.prediksi_konsentrasi(p1["D"], V, Cl, t) for t in t_curve]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(t_curve, y_pred, label=f"Model Newton-Raphson (V={V:.2f}, Cl={Cl:.2f})", color="#1f77b4", linewidth=2)
    ax.scatter(t_obs, y_obs, color="#d62728", s=75, zorder=5, label="Data Observasi Pasien 1")
    ax.set_title("Kurva Konsentrasi Obat Model Newton-Raphson (Pasien 1)", fontweight="bold")
    ax.set_xlabel("Waktu (jam)")
    ax.set_ylabel("Konsentrasi (ug/ml)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Newton-Raphson Method) Fit Kurva Pasien 1.png", dpi=160)
    plt.close(fig)


def main() -> None:
    simulasi_farmakokinetik()
    demo_akar_1d()
    simulasi_estimasi_pasien()
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
