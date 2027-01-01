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
        (1, "SUD", 80.0, 1.19, 5.00, 1.710, 7.75, 0.920),
        (2, "HAR", 80.0, 1.57, 4.33, 2.410, 7.00, 1.600),
        (3, "SOF", 80.0, 5.75, 1.60, 2.720, 7.75, 2.345),
        (4, "SUM", 80.0, 5.97, 1.01, 0.970, 7.80, 0.765),
        (5, "ISM", 80.0, 4.75, 1.48, 2.265, 7.83, 1.390),
        (6, "AHM", 80.0, 5.83, 1.51, 1.255, 8.00, 0.865),
        (7, "ROC", 80.0, 4.00, 1.82, 1.815, 6.92, 0.915),
        (8, "DJU", 80.0, 4.00, 1.82, 2.000, 6.92, 1.135),
        (9, "MUL", 80.0, 1.43, 4.17, 1.995, 7.00, 1.245),
        (10, "URI", 80.0, 4.58, 1.86, 1.270, 7.17, 0.895),
        (11, "SOE", 80.0, 1.45, 5.00, 1.545, 7.00, 1.030),
        (12, "SUW", 80.0, 4.83, 1.60, 3.355, 7.00, 3.115),
        (13, "ADI", 80.0, 1.33, 6.67, 1.455, 8.00, 0.945),
    ]
    df = pd.DataFrame(data, columns=["No", "Nama", "Dosis_mg", "Dosis_per_BB", "t1", "X1", "t2", "X2"])
    df["sigma_0"] = df[["X1", "X2"]].std(axis=1, ddof=1)
    return df


def load_reference_tables():
    npag_data = [
        (1, 23.01447754, 0.174806118, 4.023071471), (2, 6.005481583, 0.334049819, 2.006130033),
        (3, 17.01291559, 0.236036489, 4.015668864), (4, 18.01976970, 0.167188827, 3.012704166),
        (5, 19.01010374, 0.053605260, 1.019041546), (6, 20.01326753, 0.150860929, 3.019220137),
        (7, 16.00943066, 0.125930601, 2.016077220), (8, 18.01127753, 0.167564107, 3.018043637),
        (9, 33.02020001, 0.122115854, 4.032289921), (10, 20.01035995, 0.025984569, 0.519960572),
        (11, 37.02230944, 0.108981293, 4.034739161), (12, 15.01050851, 0.200835336, 3.014640524),
    ]
    npem_data = [
        (1, 23.40039070, 0.172143558, 4.028226514), (2, 6.66015625, 0.317626953, 2.115445136),
        (3, 17.42675780, 0.233361816, 4.066739847), (4, 18.92968750, 0.202148438, 3.826606760),
        (5, 19.42382610, 0.072534179, 1.408891279), (6, 20.16015620, 0.165673828, 3.340010251),
        (7, 16.92968750, 0.155566408, 2.633690673), (8, 18.37890630, 0.194970703, 3.583348282),
        (9, 33.70117190, 0.136645508, 4.605113754), (10, 20.00781250, 0.036035156, 0.720984645),
        (11, 37.26171880, 0.133056641, 4.957919141), (12, 15.42968750, 0.222753907, 3.437023174),
    ]
    return (
        pd.DataFrame(npag_data, columns=["Grid", "V_NPAG", "K_NPAG", "CL_NPAG"]),
        pd.DataFrame(npem_data, columns=["Grid", "V_NPEM", "K_NPEM", "CL_NPEM"]),
    )


def npag_newton_raphson_step(D, X, t, V0=20.0, Cl0=4.0, sigma0=0.5, alpha=0.01, tol=0.1, max_iter=50):
    V, Cl, sigma = float(V0), float(Cl0), float(max(sigma0, 1e-6))
    iters = 0
    for iters in range(1, max_iter + 1):
        V_prev, Cl_prev, sigma_prev = V, Cl, sigma
        residuals = X - nr.prediksi_konsentrasi(D, V, Cl, t)
        n = len(X)

        num_s = -n / sigma + np.sum(residuals ** 2) / (sigma ** 3)
        den_s = n / (sigma ** 2) - 3.0 * np.sum(residuals ** 2) / (sigma ** 4)
        if abs(den_s) > 1e-12:
            sigma = float(max(sigma - alpha * (num_s / den_s), 1e-4))

        exp_t = np.exp(-(Cl / V) * t)
        sig2 = sigma ** 2
        num_V = np.sum(((D * Cl / (V ** 2 * sig2) * exp_t) * t - (D / (sig2 * V)) * exp_t) * (X - X * Cl / V))
        den_V = np.sum(
            ((-3.0 * D / (V ** 2 * sig2) + 6.0 * D * Cl / (V ** 3 * sig2) * t + 2.0 * D * Cl ** 2 / (V ** 4 * sig2) * t ** 2) * exp_t)
            + (2.0 * X / V + X * Cl ** 2 / (V ** 3) - 4.0 * X * Cl / (V ** 2))
        )
        den_V = den_V if abs(den_V) >= 1e-12 else (1e-12 if den_V >= 0 else -1e-12)
        V = float(max(V + alpha * (num_V / den_V), 1e-3))

        exp_t = np.exp(-(Cl / V) * t)
        num_Cl = np.sum((D / (V * sig2)) * exp_t * t - X / sigma)
        den_Cl = np.sum((2.0 * D / (V * sigma)) * exp_t + X / V)
        den_Cl = den_Cl if abs(den_Cl) >= 1e-12 else (1e-12 if den_Cl >= 0 else -1e-12)
        Cl = float(max(Cl + alpha * (num_Cl / den_Cl), 1e-4))

        if abs(sigma - sigma_prev) <= tol and abs(V - V_prev) <= tol and abs(Cl - Cl_prev) <= tol:
            break
    return {"V": V, "K": Cl / V, "Cl": Cl, "sigma": sigma, "iterations": iters}


def save_individual_plots(df_compare: pd.DataFrame) -> None:
    grids = df_compare["Grid"]
    specs = [
        ("V_NPAG", "V_NPEM", "Volume Distribusi (V)", "Volume Distribusi V (L)", "Perbandingan NPAG vs NPEM Volume V.png"),
        ("K_NPAG", "K_NPEM", "Tetapan Eliminasi (Kel)", "Tetapan Eliminasi Kel (/jam)", "Perbandingan NPAG vs NPEM Eliminasi Kel.png"),
        ("CL_NPAG", "CL_NPEM", "Clearance (CL)", "Clearance CL (L/jam)", "Perbandingan NPAG vs NPEM Clearance CL.png"),
    ]
    for col_a, col_b, title, ylabel, filename in specs:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.plot(grids, df_compare[col_a], "o-", label="NPAG", linewidth=2)
        ax.plot(grids, df_compare[col_b], "s--", label="NPEM", linewidth=2)
        ax.set_title(f"Perbandingan Parameter NPAG vs NPEM: {title}", fontweight="bold")
        ax.set_xlabel("Grid Pasien")
        ax.set_ylabel(ylabel)
        ax.set_xticks(grids)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend()
        fig.tight_layout()
        fig.savefig(VIS_DIR / f"VISUALISASI - (Newton-Raphson Method) {filename}", dpi=160)
        plt.close(fig)


def main() -> None:
    df_patients = load_patient_dataset()
    df_npag, df_npem = load_reference_tables()

    rows = []
    for _, r in df_patients.iterrows():
        res = npag_newton_raphson_step(
            r["Dosis_per_BB"], np.array([r["X1"], r["X2"]]), np.array([r["t1"], r["t2"]]), sigma0=r["sigma_0"]
        )
        rows.append({
            "No": int(r["No"]), "Nama": r["Nama"],
            "V_est": res["V"], "K_est": res["K"], "CL_est": res["Cl"],
            "sigma_est": res["sigma"], "iterasi": res["iterations"],
        })
    print("1. Estimasi Parameter Pasien (Newton-Raphson):")
    print(pd.DataFrame(rows).to_string(index=False))

    df_compare = df_npag.merge(df_npem, on="Grid")
    print("\n2. Ringkasan Perbandingan Parameter NPAG vs NPEM:")
    for param, c1, c2 in [("V", "V_NPAG", "V_NPEM"), ("K", "K_NPAG", "K_NPEM"), ("CL", "CL_NPAG", "CL_NPEM")]:
        diff = df_compare[c2] - df_compare[c1]
        print(f"  {param:2s} | Mean NPAG={df_compare[c1].mean():7.4f} | Mean NPEM={df_compare[c2].mean():7.4f} | MAE={diff.abs().mean():.4f} | RMSE={np.sqrt((diff**2).mean()):.4f}")

    save_individual_plots(df_compare)
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
