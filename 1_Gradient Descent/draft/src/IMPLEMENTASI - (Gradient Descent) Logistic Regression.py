"""
Implementasi Klasifikasi Logistic Regression dengan Optimisasi Gradient Descent.

Modul ini membangun kelas LogisticRegression secara modular memanfaatkan pustaka
matematika inti di folder lib/, melakukan pelatihan pada dataset sintetis 6 fitur,
mengevaluasi performa klasifikasi biner, serta menyimpan tiga grafik visualisasi
terpisah di folder visualisasi/.

RUMUS MATEMATIS INTI:
- Skor linear      : z_i = w^T x_i + b
- Probabilitas     : y_hat_i = sigma(z_i) = 1 / (1 + exp(-z_i))
- Fungsi Biaya BCE : J(w, b) = -(1/m) * sum[y_i ln(y_hat_i) + (1 - y_i) ln(1 - y_hat_i)]
                               + (lambda / (2m)) * ||w||_2^2
- Gradien Analitik : nabla_w J = (1/m) * X^T (y_hat - y) + (lambda / m) * w
                     dJ / db   = (1/m) * sum(y_hat_i - y_i)
- Pembaruan Bobot  : w_{t+1} = w_t - alpha * nabla_w J
                     b_{t+1} = b_t - alpha * (dJ / db)
"""

import importlib
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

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


class LogisticRegression:
    """
    Model klasifikasi biner Logistic Regression yang dilatih dengan Batch Gradient Descent.

    RUMUS MATEMATIS:
        y_hat = sigma(X * w + b),   J(w, b) = BCE(y, y_hat) + (lambda / (2m)) * ||w||_2^2
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        lambda_l2: float = 0.0,
        fit_intercept: bool = True,
        random_state: int = 42,
        verbose: int = 0,
    ):
        """Menginisialisasi hiperparameter pelatihan Logistic Regression."""
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.lambda_l2 = lambda_l2
        self.fit_intercept = fit_intercept
        self.random_state = random_state
        self.verbose = verbose
        self.weights: List[float] = []
        self.bias: float = 0.0
        self.cost_history: List[float] = []

    def _compute_predictions(self, X: List[List[float]]) -> List[float]:
        """
        Menghitung probabilitas prediksi kelas positif untuk setiap sampel.

        RUMUS MATEMATIS:
            z_i = w . x_i + b,   y_hat_i = sigma(z_i) = 1 / (1 + exp(-z_i))
        """
        return [gd.sigmoid(gd.dot(self.weights, x_i) + self.bias) for x_i in X]

    def fit(self, X: List[List[float]], y: List[int]) -> "LogisticRegression":
        """
        Melatih parameter bobot w dan bias b memakai Batch Gradient Descent.

        RUMUS MATEMATIS:
            1) y_hat^(t) = sigma(X w^(t) + b^(t))
            2) J^(t)     = -(1/m) sum[y_i ln(y_hat_i) + (1-y_i) ln(1-y_hat_i)] + (lambda/(2m))||w||_2^2
            3) nabla_w J = (1/m) X^T (y_hat - y) + (lambda/m) w,   dJ/db = (1/m) sum(y_hat_i - y_i)
            4) w^(t+1)   = w^(t) - alpha * nabla_w J,              b^(t+1) = b^(t) - alpha * dJ/db
        """
        rng = random.Random(self.random_state)
        self.weights = [rng.gauss(0.0, 0.01) for _ in range(len(X[0]))]
        self.bias = 0.0
        self.cost_history = []

        for t in range(self.n_iterations):
            # Tahap Forward: y_hat = sigma(X w + b)
            y_pred = self._compute_predictions(X)
            # Evaluasi fungsi biaya Binary Cross-Entropy (+ L2)
            cost = gd.binary_cross_entropy(y, y_pred, self.lambda_l2, self.weights)
            self.cost_history.append(cost)

            # Tahap Backward: hitung gradien nabla_w J dan dJ/db
            dW, db = gd.compute_gradient_logistic(X, y, y_pred, self.lambda_l2, self.weights)
            if not self.fit_intercept:
                db = 0.0

            # Tahap Pembaruan Parameter: theta_{t+1} = theta_t - alpha * grad
            self.weights, self.bias = gd.gradient_descent_step(
                self.weights, self.bias, dW, db, self.learning_rate
            )

            if self.verbose and (t % self.verbose == 0 or t == self.n_iterations - 1):
                print(f"Iterasi {t:4d} | Cost J(w, b): {cost:.6f}")
        return self

    def predict_proba(self, X: List[List[float]]) -> List[float]:
        """Mengembalikan vektor probabilitas prediksi kelas positif sigma(X w + b)."""
        return self._compute_predictions(X)

    def predict(self, X: List[List[float]], threshold: float = 0.5) -> List[int]:
        """Mengubah probabilitas menjadi kelas biner {0, 1} berdasarkan nilai ambang threshold."""
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    def evaluate(self, X: List[List[float]], y: List[int], threshold: float = 0.5) -> Dict[str, float]:
        """Menghitung metrik evaluasi lengkap (TP, TN, FP, FN, Accuracy, Precision, Recall, F1, ROC AUC)."""
        y_prob = self.predict_proba(X)
        y_pred = [1 if p >= threshold else 0 for p in y_prob]
        tp, tn, fp, fn = gd.confusion_matrix(y, y_pred)
        return {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": gd.accuracy(y, y_pred),
            "precision": gd.precision(y, y_pred),
            "recall": gd.recall(y, y_pred),
            "f1_score": gd.f1_score(y, y_pred),
            "roc_auc": gd.roc_auc(y, y_prob),
        }


def prepare_dataset(seed: int = 42) -> Tuple[List[List[float]], List[int]]:
    """
    Menyiapkan dataset klasifikasi biner seimbang berisi 100 sampel dengan 6 fitur numerik.
    """
    rng = random.Random(seed)
    class0 = [
        [0, 1, 3, 2, 108, 1.5], [0, 1, 2, 3, 129, 2.6], [0, 0, 2, 2, 160, 3.6],
        [0, 0, 1, 3, 147, 1.4], [0, 1, 0, 3, 155, 3.1], [2, 1, 1, 1, 142, 0.6],
        [1, 0, 0, 3, 168, 1.0], [1, 0, 0, 2, 160, 1.8], [2, 0, 2, 3, 173, 3.2],
    ]
    class1 = [
        [3, 1, 0, 0, 190, 0.2], [3, 1, 1, 0, 185, 0.4], [2, 1, 0, 1, 180, 0.5],
        [3, 0, 0, 0, 195, 0.1], [2, 1, 0, 0, 178, 0.3],
    ]
    X = class0 + class1
    y = [0] * len(class0) + [1] * len(class1)

    for _ in range(50 - len(class0)):
        X.append([
            rng.randint(0, 2), rng.randint(0, 1), rng.randint(0, 3),
            rng.randint(1, 3), rng.randint(105, 170), round(rng.uniform(0.5, 3.8), 1),
        ])
        y.append(0)
    for _ in range(50 - len(class1)):
        X.append([
            rng.randint(1, 3), rng.randint(0, 1), rng.randint(0, 2),
            rng.randint(0, 2), rng.randint(155, 200), round(rng.uniform(0.1, 1.8), 1),
        ])
        y.append(1)
    return X, y


def save_plots(cost_history: List[float], y_true: List[int], y_prob: List[float], y_pred: List[int]) -> None:
    """Menyimpan 3 grafik visualisasi terpisah (1 grafik = 1 file PNG, resolusi 200 DPI)."""
    tp, tn, fp, fn = gd.confusion_matrix(y_true, y_pred)
    acc = gd.accuracy(y_true, y_pred)

    # Grafik 1: Konvergensi Cost Function
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(range(len(cost_history)), cost_history, color="#b22222", linewidth=2.2, label="BCE Cost J(w, b)")
    ax.set_title("Konvergensi Cost Function Logistic Regression", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Iterasi (t)", fontsize=11)
    ax.set_ylabel("Binary Cross-Entropy Cost J(w, b)", fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Core Cost Convergence.png", dpi=200)
    plt.close(fig)

    # Grafik 2: Distribusi Probabilitas Prediksi
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    idx_c0 = [i for i, yt in enumerate(y_true) if yt == 0]
    idx_c1 = [i for i, yt in enumerate(y_true) if yt == 1]
    ax.scatter(idx_c0, [y_prob[i] for i in idx_c0], color="#1f77b4", s=38, alpha=0.85, label="Kelas Aktual 0")
    ax.scatter(idx_c1, [y_prob[i] for i in idx_c1], color="#d62728", s=38, alpha=0.85, label="Kelas Aktual 1")
    ax.axhline(0.5, color="#222222", linestyle=":", linewidth=1.4, label="Threshold Keputusan (0.5)")
    ax.axvline(len(y_prob) // 2 - 0.5, color="#666666", linestyle="--", linewidth=1.1, label="Pemisah Indeks Kelas")
    ax.set_title("Distribusi Probabilitas Prediksi Logistic Regression", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Indeks Sampel", fontsize=11)
    ax.set_ylabel("Probabilitas Prediksi P(y = 1 | x)", fontsize=11)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best", frameon=True, fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Core Predicted Probabilities.png", dpi=200)
    plt.close(fig)

    # Grafik 3: Confusion Matrix
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    cm = [[tp, fn], [fp, tn]]
    im = ax.imshow(cm, cmap="Reds", alpha=0.55)
    ax.set_aspect("equal")
    ax.set_title(f"Confusion Matrix Logistic Regression (Accuracy = {acc:.3f})", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Prediksi Positif (1)", "Prediksi Negatif (0)"], fontsize=10.5)
    ax.set_yticklabels(["Aktual Positif (1)", "Aktual Negatif (0)"], fontsize=10.5)
    labels = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{labels[i][j]} = {cm[i][j]}",
                ha="center", va="center", fontsize=13, fontweight="bold", color="#111111",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Core Confusion Matrix.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Menjalankan pelatihan utama, mencetak evaluasi, dan menghasilkan visualisasi."""
    X, y = prepare_dataset(seed=42)
    model = LogisticRegression(learning_rate=0.0001, n_iterations=1000, verbose=200)
    model.fit(X, y)
    metrics = model.evaluate(X, y)

    print(f"Bobot Akhir  : {[round(w, 6) for w in model.weights]} | Bias: {model.bias:.6f}")
    print(
        f"Confusion Mtx: TP={metrics['tp']}, TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}"
    )
    print(
        f"Metrik Akhir : Accuracy={metrics['accuracy']:.4f} | Precision={metrics['precision']:.4f} | "
        f"Recall={metrics['recall']:.4f} | F1={metrics['f1_score']:.4f} | ROC AUC={metrics['roc_auc']:.4f}"
    )
    save_plots(model.cost_history, y, model.predict_proba(X), model.predict(X))
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
