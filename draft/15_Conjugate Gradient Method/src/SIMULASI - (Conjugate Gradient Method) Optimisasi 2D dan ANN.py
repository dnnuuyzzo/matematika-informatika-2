import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

cg_lib = importlib.import_module("LIBRARY - (Conjugate Gradient Method) Math Library")


def demo_2d_trajectory() -> None:
    print("SIMULASI 1: LINTASAN 2D GRADIENT DESCENT vs CONJUGATE GRADIENT")
    f_2d = lambda w: 0.5 * (10.0 * w[0] ** 2 + w[1] ** 2)
    g_2d = lambda w: np.array([10.0 * w[0], w[1]])
    w_start = np.array([2.0, 4.0])

    w_gd, path_gd = w_start.copy(), [w_start.copy()]
    for _ in range(15):
        d = -g_2d(w_gd)
        alpha = cg_lib.LineSearch.backtracking(f_2d, g_2d, w_gd, d)
        w_gd = w_gd + alpha * d
        path_gd.append(w_gd.copy())

    w_cg, path_cg = w_start.copy(), [w_start.copy()]
    g = g_2d(w_cg)
    d = -g
    for _ in range(15):
        alpha = cg_lib.LineSearch.backtracking(f_2d, g_2d, w_cg, d)
        w_new = w_cg + alpha * d
        g_new = g_2d(w_new)
        beta = max(0.0, float(np.dot(g_new, g_new - g)) / (float(np.dot(g, g)) + 1e-12))
        d = -g_new + beta * d
        w_cg, g = w_new, g_new
        path_cg.append(w_cg.copy())

    path_gd, path_cg = np.array(path_gd), np.array(path_cg)
    X, Y = np.meshgrid(np.linspace(-2.5, 2.5, 100), np.linspace(-4.5, 4.5, 100))
    Z = 0.5 * (10.0 * X ** 2 + Y ** 2)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.contour(X, Y, Z, levels=20, cmap="viridis", alpha=0.65)
    ax.plot(path_gd[:, 0], path_gd[:, 1], "o--", color="crimson", label="Gradient Descent (Zig-Zag)")
    ax.plot(path_cg[:, 0], path_cg[:, 1], "s-", color="dodgerblue", linewidth=2, label="Conjugate Gradient Polak-Ribiere")
    ax.scatter([0], [0], color="gold", s=120, zorder=5, edgecolors="black", label="Minimum Global (0, 0)")
    ax.set_title("Perbandingan Lintasan Optimisasi 2D: GD vs CG Polak-Ribiere", fontweight="bold")
    ax.set_xlabel("Parameter X1")
    ax.set_ylabel("Parameter X2")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Conjugate Gradient Method) Simulasi Lintasan 2D.png", dpi=150)
    plt.close(fig)


def demo_ann_ahh() -> None:
    print("SIMULASI 2: PELATIHAN ANN DENGAN CG-PR PADA DATA AHH")
    df = cg_lib.load_ahh_dataset().iloc[:12]
    raw = df.iloc[:, 1:].values.astype(float)
    norm = cg_lib.min_max_normalize(raw, raw.min(), raw.max())
    X_tr, y_tr = norm[:, :5], norm[:, 5:6]

    fig, ax = plt.subplots(figsize=(8, 5))
    for h in [5, 10, 55]:
        nn = cg_lib.NeuralNetworkCG(5, h, seed=42)
        losses = nn.fit(X_tr, y_tr, epochs=200, restart_interval=20)
        print(f"  Arsitektur 5-{h}-1 | Final MSE={losses[-1]:.8f}")
        ax.plot(losses, linewidth=2, label=f"Arsitektur 5-{h}-1")

    ax.set_yscale("log")
    ax.set_title("Kurva Penurunan MSE Pelatihan ANN dengan Conjugate Gradient", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (Skala Log)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Conjugate Gradient Method) Simulasi Kurva MSE ANN.png", dpi=150)
    plt.close(fig)


def main() -> None:
    demo_2d_trajectory()
    demo_ann_ahh()
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
