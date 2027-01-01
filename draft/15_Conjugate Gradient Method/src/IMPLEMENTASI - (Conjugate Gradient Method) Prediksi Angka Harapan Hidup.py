import importlib
import sys
import time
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

cg_lib = importlib.import_module("LIBRARY - (Conjugate Gradient Method) Math Library")


def main() -> None:
    print("IMPLEMENTASI PREDIKSI ANGKA HARAPAN HIDUP DENGAN CONJUGATE GRADIENT")
    df_raw = cg_lib.load_ahh_dataset()
    raw_vals = df_raw.iloc[:, 1:].values.astype(float)
    d_min, d_max = float(raw_vals.min()), float(raw_vals.max())
    norm_vals = cg_lib.min_max_normalize(raw_vals, d_min, d_max)
    X_train, y_train = norm_vals[:, :5], norm_vals[:, 5:6]

    summary = []
    fig, ax = plt.subplots(figsize=(9, 5))
    for h in [10, 55, 65, 75]:
        t0 = time.perf_counter()
        model = cg_lib.NeuralNetworkCG(5, h, seed=42)
        history = model.fit(X_train, y_train, method="polak_ribiere", epochs=400, restart_interval=20)
        elapsed = time.perf_counter() - t0

        y_pred_real = cg_lib.min_max_denormalize(model.predict(X_train), d_min, d_max)
        y_real = cg_lib.min_max_denormalize(y_train, d_min, d_max)
        mae = float(np.mean(np.abs(y_real - y_pred_real)))
        rmse = float(np.sqrt(np.mean((y_real - y_pred_real) ** 2)))
        summary.append({"Arsitektur": f"5-{h}-1", "MSE (Norm)": history[-1], "RMSE (Tahun)": rmse, "MAE (Tahun)": mae, "Epoch": len(history) - 1, "Waktu (s)": round(elapsed, 3)})
        ax.plot(history, linewidth=2, label=f"Arsitektur 5-{h}-1 (MSE: {history[-1]:.2e})")
        print(f"  5-{h}-1 | Time={elapsed:.2f}s | MSE={history[-1]:.8f} | RMSE={rmse:.4f}")

    ax.set_yscale("log")
    ax.set_title("Kurva Konvergensi Pelatihan Berbagai Arsitektur ANN (CG-PR)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (Skala Log)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Conjugate Gradient Method) Kurva Konvergensi Arsitektur ANN.png", dpi=150)
    plt.close(fig)

    print("\nRingkasan Evaluasi:\n", pd.DataFrame(summary).to_string(index=False))
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
