import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

nr = importlib.import_module("LIBRARY - (Newton-Raphson Method) Math Library")


def load_patient_dataset() -> pd.DataFrame:
    data = [
        {"id": 1, "nama": "SUD", "dose": 80.0, "t1": 5.00, "y1": 1.710, "t2": 7.75, "y2": 0.920},
        {"id": 2, "nama": "HAR", "dose": 80.0, "t1": 4.33, "y1": 2.410, "t2": 7.00, "y2": 1.600},
        {"id": 3, "nama": "SOF", "dose": 80.0, "t1": 1.60, "y1": 2.720, "t2": 7.75, "y2": 2.345},
        {"id": 4, "nama": "SUM", "dose": 80.0, "t1": 1.01, "y1": 0.970, "t2": 7.80, "y2": 0.765},
        {"id": 5, "nama": "ISM", "dose": 80.0, "t1": 1.48, "y1": 2.265, "t2": 7.83, "y2": 1.390},
        {"id": 6, "nama": "AHM", "dose": 80.0, "t1": 1.51, "y1": 1.255, "t2": 8.00, "y2": 0.865},
        {"id": 7, "nama": "ROC", "dose": 80.0, "t1": 1.82, "y1": 1.815, "t2": 6.92, "y2": 0.915},
        {"id": 8, "nama": "DJU", "dose": 80.0, "t1": 1.82, "y1": 2.000, "t2": 6.92, "y2": 1.135},
        {"id": 9, "nama": "MUL", "dose": 80.0, "t1": 4.17, "y1": 1.995, "t2": 7.00, "y2": 1.245},
        {"id": 10, "nama": "URI", "dose": 80.0, "t1": 1.86, "y1": 1.270, "t2": 7.17, "y2": 0.895},
        {"id": 11, "nama": "SOE", "dose": 80.0, "t1": 5.00, "y1": 1.545, "t2": 7.00, "y2": 1.030},
        {"id": 12, "nama": "SUW", "dose": 80.0, "t1": 1.60, "y1": 3.355, "t2": 7.00, "y2": 3.115},
        {"id": 13, "nama": "ADI", "dose": 80.0, "t1": 6.67, "y1": 1.455, "t2": 8.00, "y2": 0.945},
    ]
    return pd.DataFrame(data)


def generate_synthetic_pk_data(n_patients: int = 30, true_V: float = 20.0, true_Cl: float = 3.0,
                               dose: float = 80.0, noise_std: float = 0.15, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_patients):
        t1, t2 = rng.uniform(1.0, 3.0), rng.uniform(5.0, 8.5)
        y1 = max(0.05, float(nr.prediksi_konsentrasi(dose, true_V, true_Cl, t1)) + rng.normal(0, noise_std))
        y2 = max(0.05, float(nr.prediksi_konsentrasi(dose, true_V, true_Cl, t2)) + rng.normal(0, noise_std))
        rows.append({"id": i + 1, "dose": dose, "t1": t1, "y1": y1, "t2": t2, "y2": y2})
    return pd.DataFrame(rows)


def main() -> None:
    df_patients = load_patient_dataset()
    comp_results = []
    print("[Eksperimen 1] Perbandingan Estimasi V: Newton-Raphson vs Gradient Descent")
    for _, row in df_patients.iterrows():
        obs = [(row["t1"], row["y1"]), (row["t2"], row["y2"])]
        v_nr, _, _ = nr.newton_raphson_opt(
            lambda v, o=obs, d=row["dose"]: nr.log_likelihood_pasien(o, d, v, 4.0, 0.5), 20.0, max_iter=20, tol=1e-3
        )
        gd_res = nr.custom_gradient_descent_pk(obs, row["dose"], V0=20.0, Cl0=4.0, lr=0.0005, max_iter=300)
        comp_results.append({"pasien": row["nama"], "nr_v": v_nr, "gd_v": gd_res["V"]})
        if row["id"] <= 5:
            print(f"  {row['nama']:<5} | NR V={v_nr:7.4f} | GD V={gd_res['V']:7.4f} | GD Cl={gd_res['Cl']:7.4f}")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    names = [r["pasien"] for r in comp_results]
    x_idx = np.arange(len(names))
    w = 0.35
    ax.bar(x_idx - w / 2, [r["nr_v"] for r in comp_results], w, label="Newton-Raphson", color="#4c72b0")
    ax.bar(x_idx + w / 2, [r["gd_v"] for r in comp_results], w, label="Gradient Descent", color="#dd8452")
    ax.set_title("Perbandingan Estimasi Volume Distribusi V: Newton-Raphson vs Gradient Descent", fontweight="bold")
    ax.set_xlabel("Pasien")
    ax.set_ylabel("Volume Distribusi V (L)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(names)
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6, axis="y")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Newton-Raphson Method) Perbandingan Estimasi V NR vs GD.png", dpi=160)
    plt.close(fig)

    print("\n[Eksperimen 2] Uji Robustness terhadap Variasi Noise")
    noise_levels = [0.05, 0.10, 0.20, 0.30, 0.40]
    robustness_scores = []
    for nl in noise_levels:
        df_t = generate_synthetic_pk_data(n_patients=50, noise_std=nl)
        succ = 0
        for _, row in df_t.iterrows():
            obs = [(row["t1"], row["y1"]), (row["t2"], row["y2"])]
            try:
                v_est, _, _ = nr.newton_raphson_opt(
                    lambda v, o=obs, d=row["dose"], s=nl: nr.log_likelihood_pasien(o, d, v, 3.0, s), 20.0, max_iter=20
                )
                if 10.0 <= v_est <= 35.0:
                    succ += 1
            except (ValueError, ZeroDivisionError, OverflowError):
                pass
        pct = succ / 50.0 * 100.0
        robustness_scores.append(pct)
        print(f"  sigma={nl:.2f} -> Konvergensi sukses: {pct:.1f}%")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(noise_levels, robustness_scores, marker="o", color="#8172b3", linewidth=2, markersize=7)
    ax.set_title("Analisis Robustness Newton-Raphson terhadap Tingkat Noise", fontweight="bold")
    ax.set_xlabel("Standar Deviasi Noise (sigma)")
    ax.set_ylabel("Persentase Konvergensi Sukses (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Newton-Raphson Method) Analisis Robustness Noise.png", dpi=160)
    plt.close(fig)
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
