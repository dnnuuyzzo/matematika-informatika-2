"""
Simulasi Langkah demi Langkah (Step-by-Step Walkthrough) Algoritma Gradient Descent.

Skrip ini menelusuri setiap tahapan matematis inti dalam Logistic Regression berbasis
Gradient Descent secara transparan:
1. Pemetaan skor linear z menuju probabilitas melalui fungsi Sigmoid.
2. Pelacakan detail 1 iterasi manual (forward pass, loss, gradien, dan pembaruan bobot).
3. Pelatihan penuh 1000 iterasi pada data 1 fitur beserta visualisasi konvergensi.

RUMUS MATEMATIS YANG DITELUSURI:
- Forward pass  : z_i = w * x_i + b,   y_hat_i = sigma(z_i) = 1 / (1 + e^(-z_i))
- Fungsi Biaya  : J(w, b) = -(1/m) * sum[y_i ln(y_hat_i) + (1 - y_i) ln(1 - y_hat_i)]
- Gradien       : dJ/dw = (1/m) * sum[(y_hat_i - y_i) * x_i]
                  dJ/db = (1/m) * sum[(y_hat_i - y_i)]
- Pembaruan     : w_baru = w_lama - alpha * (dJ/dw)
                  b_baru = b_lama - alpha * (dJ/db)
"""

import importlib
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

gd = importlib.import_module("LIBRARY - (Gradient Descent) Math Library")


def simulate_sigmoid_stage() -> None:
    """
    Tahap 1: Mensimulasikan pemetaan fungsi aktivasi sigmoid sigma(z) = 1 / (1 + e^-z)
    dan turunannya sigma'(z) = sigma(z)(1 - sigma(z)) serta menyimpan plot kurva sigmoid.
    """
    print("=" * 72)
    print("SIMULASI TAHAP 1: PEMETAAN FUNGSI SIGMOID sigma(z) = 1 / (1 + e^(-z))")
    print("=" * 72)
    for z in [-6.0, -2.0, -1.0, 0.0, 1.0, 2.0, 6.0]:
        p = gd.sigmoid(z)
        dp = gd.sigmoid_derivative(z)
        print(
            f"z={z:>5.1f} | e^(-z)={math.exp(-z):>10.4f} | "
            f"sigma(z)={p:>9.6f} | sigma'(z)={dp:>8.6f} | kelas={int(p >= 0.5)}"
        )

    zs = [i * 0.2 for i in range(-50, 51)]
    ps = [gd.sigmoid(z) for z in zs]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(zs, ps, color="#c0392b", linewidth=2.4, label=r"$\sigma(z) = \frac{1}{1 + e^{-z}}$")
    ax.axhline(0.5, color="#222222", linestyle=":", linewidth=1.3, label="Threshold Keputusan (0.5)")
    ax.axvline(0.0, color="#7f8c8d", linestyle="--", linewidth=1.1, label="Titik Infleksi (z = 0)")
    ax.scatter([0.0], [0.5], color="#2c3e50", s=55, zorder=5)
    ax.set_title("Kurva Fungsi Aktivasi Sigmoid pada Klasifikasi Biner", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Skor Linear (z = w^T x + b)", fontsize=11)
    ax.set_ylabel("Probabilitas Prediksi sigma(z)", fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Simulasi Kurva Sigmoid.png", dpi=200)
    plt.close(fig)


def simulate_single_iteration() -> None:
    """
    Tahap 2: Membedah satu iterasi Gradient Descent secara numerik untuk 4 sampel:
    Forward -> Binary Cross-Entropy -> Gradien -> Pembaruan Parameter.
    """
    print("\n" + "=" * 72)
    print("SIMULASI TAHAP 2: PELACAKAN DETAIL SATU ITERASI MANUAL")
    print("=" * 72)
    X = [[1.0], [2.0], [3.0], [4.0]]
    Y = [0, 0, 1, 1]
    W, b, alpha = [0.0], 0.0, 0.1

    # 1. Forward Pass: z_i = w * x_i + b, y_hat_i = sigma(z_i)
    z_vals = [gd.dot(x, W) + b for x in X]
    y_pred = [gd.sigmoid(z) for z in z_vals]

    # 2. Loss: J(w, b) = -(1/m) * sum[y_i ln(y_hat_i) + (1 - y_i) ln(1 - y_hat_i)]
    cost = gd.binary_cross_entropy(Y, y_pred)

    # 3. Gradien: dJ/dw = (1/m) sum((y_hat_i - y_i) x_i), dJ/db = (1/m) sum(y_hat_i - y_i)
    dW, db = gd.compute_gradient_logistic(X, Y, y_pred, 0.0, W)

    # 4. Pembaruan: w_new = w - alpha * dJ/dw, b_new = b - alpha * dJ/db
    W_new, b_new = gd.gradient_descent_step(W, b, dW, db, alpha)

    # Evaluasi cost setelah 1 langkah pembaruan
    y_pred_after = [gd.sigmoid(gd.dot(x, W_new) + b_new) for x in X]
    cost_after = gd.binary_cross_entropy(Y, y_pred_after)

    print(f"Parameter Awal : w0 = {W[0]:.4f}, b0 = {b:.4f}, alpha = {alpha}")
    print("Langkah Forward & Residu per Sampel:")
    for i, (x_i, y_i, z_i, p_i) in enumerate(zip(X, Y, z_vals, y_pred), start=1):
        print(f"  Sampel {i}: x={x_i[0]:.1f}, y={y_i} -> z={z_i:.4f}, y_hat={p_i:.4f}, (y_hat - y)={p_i - y_i:+.4f}")
    print(f"Langkah Loss   : J(w0, b0) = {cost:.6f}")
    print(f"Langkah Gradien: dJ/dw = {dW[0]:.6f}, dJ/db = {db:.6f}")
    print(f"Langkah Update : w1 = {W_new[0]:.6f}, b1 = {b_new:.6f} -> J(w1, b1) = {cost_after:.6f}")


def simulate_full_training() -> None:
    """
    Tahap 3: Menjalankan 1000 iterasi penuh Batch Gradient Descent pada dataset 1 fitur
    dan memvisualisasikan kurva penurunan Binary Cross-Entropy.
    """
    print("\n" + "=" * 72)
    print("SIMULASI TAHAP 3: PELATIHAN PENUH 1000 ITERASI (1 FITUR)")
    print("=" * 72)
    X = [[1.0], [2.0], [2.5], [3.0], [4.0], [5.0], [5.5], [6.0]]
    Y = [0, 0, 0, 0, 1, 1, 1, 1]
    W, b, alpha = [0.0], 0.0, 0.5
    cost_history = []

    for _ in range(1000):
        # Forward -> Loss -> Gradien -> Update
        y_pred = [gd.sigmoid(gd.dot(x, W) + b) for x in X]
        cost_history.append(gd.binary_cross_entropy(Y, y_pred))
        dW, db = gd.compute_gradient_logistic(X, Y, y_pred, 0.0, W)
        W, b = gd.gradient_descent_step(W, b, dW, db, alpha)

    y_pred_final = [1 if gd.sigmoid(gd.dot(x, W) + b) >= 0.5 else 0 for x in X]
    boundary_x = -b / W[0] if abs(W[0]) > 1e-12 else float("nan")
    print(
        f"Hasil Akhir    : w = {W[0]:.4f}, b = {b:.4f} | Batas Keputusan x* = -b/w = {boundary_x:.4f}"
    )
    print(
        f"Cost Awal->Akhir: {cost_history[0]:.6f} -> {cost_history[-1]:.6f} | "
        f"Accuracy = {gd.accuracy(Y, y_pred_final):.2f} | F1 = {gd.f1_score(Y, y_pred_final):.2f}"
    )

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(cost_history, color="#c0392b", linewidth=2.2, label="BCE Cost J(w, b)")
    ax.set_title("Konvergensi Cost Function pada Simulasi 1 Fitur (1000 Iterasi)", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Iterasi (t)", fontsize=11)
    ax.set_ylabel("Binary Cross-Entropy Cost J(w, b)", fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Simulasi Konvergensi Cost.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Menjalankan ketiga tahap simulasi langkah demi langkah."""
    simulate_sigmoid_stage()
    simulate_single_iteration()
    simulate_full_training()
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
