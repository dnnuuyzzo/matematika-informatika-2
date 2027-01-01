"""
Eksperimen Modular Karakteristik Gradient Descent pada Logistic Regression.

Skrip ini menjalankan lima eksperimen terstruktur untuk menganalisis sensitivitas
dan perilaku algoritma Gradient Descent menggunakan fungsi-fungsi inti dari pustaka
matematika mandiri di folder lib/:
1. Pengaruh Learning Rate (alpha) terhadap laju konvergensi.
2. Ablasi Feature Scaling (standardisasi Z-score) dan parameter bias (intercept).
3. Perbandingan varian optimizer (Batch GD, Batch GD + L2, Mini-Batch, SGD, Momentum, Adam).
4. Tuning threshold klasifikasi pada dataset kelas tidak seimbang (imbalanced).
5. Evaluasi keterbatasan batas keputusan linear pada dataset non-linear (two moons).

RUMUS MATEMATIS INTI (DIAKSES MELALUI PUSTAKA lib/):
- Standardisasi : z_ij = (x_ij - mu_j) / sigma_j
- Aktivasi      : y_hat_i = sigma(w^T x_i + b)
- Loss BCE + L2 : J(w, b) = -(1/m) sum[y_i ln(y_hat_i) + (1-y_i) ln(1-y_hat_i)] + (lambda/(2m))||w||_2^2
- Gradien       : nabla_w J = (1/m) X^T (y_hat - y) + (lambda/m) w,  dJ/db = (1/m) sum(y_hat_i - y_i)
- Pembaruan     : Batch GD / SGD / Momentum / Adam melalui gd.*_step
"""

import importlib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification, make_moons

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

gd = importlib.import_module("LIBRARY - (Gradient Descent) Math Library")
plt.style.use("seaborn-v0_8-whitegrid")


class ModularClassifier:
    """
    Klasifikator biner Logistic Regression modular yang memanfaatkan seluruh rumus
    inti (sigmoid, BCE, gradien, dan optimizer) langsung dari pustaka lib/.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        optimizer: str = "batch",
        batch_size: int = 32,
        lambda_l2: float = 0.0,
        fit_intercept: bool = True,
        beta: float = 0.9,
        beta1: float = 0.9,
        beta2: float = 0.999,
        random_state: int = 42,
    ):
        """Menginisialisasi konfigurasi optimizer dan hiperparameter model."""
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.optimizer = optimizer.lower()
        self.batch_size = batch_size
        self.lambda_l2 = lambda_l2
        self.fit_intercept = fit_intercept
        self.beta = beta
        self.beta1 = beta1
        self.beta2 = beta2
        self.random_state = random_state
        self.weights: List[float] = []
        self.bias: float = 0.0
        self.cost_history: List[float] = []

    def _predict_proba_list(self, X_list: List[List[float]], w: List[float], b: float) -> List[float]:
        """Menghitung probabilitas prediksi sigma(w . x_i + b) memakai fungsi lib/."""
        return [gd.sigmoid(gd.dot(row, w) + b) for row in X_list]

    def _update_on_batch(
        self,
        X_batch: List[List[float]],
        y_batch: List[int],
        w: List[float],
        b: float,
        v_w: List[float],
        v_b: float,
        m_w: List[float],
        m_b: float,
        step_idx: int,
    ) -> Tuple[List[float], float, List[float], float, List[float], float]:
        """
        Menghitung gradien logistik dan memperbarui parameter memakai fungsi optimizer di lib/.

        RUMUS MATEMATIS:
            dW, db = compute_gradient_logistic(X_batch, y_batch, y_hat, lambda_l2, w)
            theta_{t+1} = step_rule(theta_t, dW, db, alpha)
        """
        y_pred = self._predict_proba_list(X_batch, w, b)
        dW, db = gd.compute_gradient_logistic(X_batch, y_batch, y_pred, self.lambda_l2, w)
        if not self.fit_intercept:
            db = 0.0

        if self.optimizer in ("batch", "minibatch"):
            w, b = gd.gradient_descent_step(w, b, dW, db, self.learning_rate)
        elif self.optimizer == "sgd":
            w, b = gd.sgd_step(w, b, dW, db, self.learning_rate)
        elif self.optimizer == "momentum":
            w, b, v_w, v_b = gd.momentum_step(w, b, dW, db, v_w, v_b, self.learning_rate, beta=self.beta)
        elif self.optimizer == "adam":
            w, b, m_w, m_b, v_w, v_b = gd.adam_step(
                w, b, dW, db, m_w, m_b, v_w, v_b,
                t=step_idx, learning_rate=self.learning_rate, beta1=self.beta1, beta2=self.beta2,
            )
        else:
            raise ValueError(f"Optimizer tidak dikenal: '{self.optimizer}'.")
        return w, b, v_w, v_b, m_w, m_b

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ModularClassifier":
        """Melatih model menggunakan skema Batch, Mini-Batch, SGD, Momentum, atau Adam."""
        rng = np.random.default_rng(self.random_state)
        X_list = np.asarray(X, dtype=float).tolist()
        y_list = np.asarray(y, dtype=int).tolist()
        m = len(X_list)
        n = len(X_list[0])

        w = [0.0] * n
        b = 0.0
        v_w = [0.0] * n
        v_b = 0.0
        m_w = [0.0] * n
        m_b = 0.0
        step_idx = 0
        self.cost_history = []

        for _ in range(self.n_iterations):
            if self.optimizer in ("batch", "momentum", "adam"):
                step_idx += 1
                w, b, v_w, v_b, m_w, m_b = self._update_on_batch(
                    X_list, y_list, w, b, v_w, v_b, m_w, m_b, step_idx
                )
            elif self.optimizer == "minibatch":
                perm = rng.permutation(m)
                for start in range(0, m, self.batch_size):
                    sub = perm[start : start + self.batch_size]
                    X_sub = [X_list[i] for i in sub]
                    y_sub = [y_list[i] for i in sub]
                    step_idx += 1
                    w, b, v_w, v_b, m_w, m_b = self._update_on_batch(
                        X_sub, y_sub, w, b, v_w, v_b, m_w, m_b, step_idx
                    )
            elif self.optimizer == "sgd":
                for idx in rng.permutation(m):
                    step_idx += 1
                    w, b, v_w, v_b, m_w, m_b = self._update_on_batch(
                        [X_list[idx]], [y_list[idx]], w, b, v_w, v_b, m_w, m_b, step_idx
                    )
            else:
                raise ValueError(f"Optimizer tidak dikenal: '{self.optimizer}'.")

            self.weights = w
            self.bias = b
            y_full = self._predict_proba_list(X_list, w, b)
            self.cost_history.append(gd.binary_cross_entropy(y_list, y_full, self.lambda_l2, w))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Menghitung vektor probabilitas prediksi kelas positif untuk matriks fitur X."""
        X_list = np.asarray(X, dtype=float).tolist()
        return np.asarray(self._predict_proba_list(X_list, self.weights, self.bias), dtype=float)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Mengonversi probabilitas menjadi label prediksi biner {0, 1}."""
        return (self.predict_proba(X) >= threshold).astype(int)


def _split_train_test(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.25, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Membagi dataset menjadi himpunan latih dan uji secara acak terkendali."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_size)
    te, tr = idx[:n_test], idx[n_test:]
    return X[tr], X[te], y[tr], y[te]


def generate_datasets(seed: int = 42) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Membangkitkan tiga dataset sintetis: linear berskala heterogen, imbalanced, dan non-linear moons."""
    X_lin, y_lin = make_classification(
        n_samples=600, n_features=6, n_informative=4, n_redundant=1, class_sep=1.2, random_state=seed
    )
    # Mensimulasikan perbedaan skala fitur (contoh: puluhan hingga ratusan)
    X_lin[:, 4] = X_lin[:, 4] * 30.0 + 140.0
    X_lin[:, 5] = X_lin[:, 5] * 1.5 + 2.0

    X_imb, y_imb = make_classification(
        n_samples=600, n_features=6, n_informative=4, n_redundant=1,
        weights=[0.9, 0.1], class_sep=1.0, random_state=seed,
    )
    X_moon, y_moon = make_moons(n_samples=600, noise=0.2, random_state=seed)
    return {
        "linear": _split_train_test(X_lin, y_lin, test_size=0.25, seed=seed),
        "imbalanced": _split_train_test(X_imb, y_imb, test_size=0.25, seed=seed),
        "nonlinear": _split_train_test(X_moon, y_moon, test_size=0.25, seed=seed),
    }


def _scale_pair(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Menstandardisasi data latih dan uji menggunakan parameter (mu, sigma) dari data latih
    melalui fungsi fit_standardizer dan transform_standardize pada pustaka lib/.

    RUMUS MATEMATIS: z = (x - mu_train) / sigma_train
    """
    means, stds = gd.fit_standardizer(X_train.tolist())
    X_tr = np.asarray(gd.transform_standardize(X_train.tolist(), means, stds), dtype=float)
    X_te = np.asarray(gd.transform_standardize(X_test.tolist(), means, stds), dtype=float)
    return X_tr, X_te


def run_learning_rate_exp(X_train, X_test, y_train, y_test) -> None:
    """Eksperimen 1: Membandingkan laju penurunan cost untuk 5 nilai learning rate alpha."""
    print("\n[EKSPERIMEN 1] Pengaruh Learning Rate (alpha)")
    X_tr, X_te = _scale_pair(X_train, X_test)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for alpha in [0.0001, 0.001, 0.01, 0.1, 1.0]:
        model = ModularClassifier(learning_rate=alpha, n_iterations=300).fit(X_tr, y_train)
        preds = model.predict(X_te).tolist()
        print(f"  alpha={alpha:<7} | Cost Akhir={model.cost_history[-1]:.4f} | Acc Uji={gd.accuracy(y_test.tolist(), preds):.4f}")
        ax.plot(model.cost_history, linewidth=2.0, label=f"alpha = {alpha}")
    ax.set_title("Eksperimen 1: Konvergensi Cost pada Variasi Learning Rate", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Iterasi (t)", fontsize=11)
    ax.set_ylabel("Binary Cross-Entropy Cost J(w, b)", fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Eksperimen Learning Rate.png", dpi=200)
    plt.close(fig)


def run_ablation_exp(X_train, X_test, y_train, y_test) -> None:
    """Eksperimen 2: Studi ablasi dampak standardisasi Z-score dan parameter bias b."""
    print("\n[EKSPERIMEN 2] Ablasi Feature Scaling & Bias")
    X_tr, X_te = _scale_pair(X_train, X_test)
    configs = [
        ("Raw Data + Bias (alpha=0.0001)", X_train, X_test, 0.0001, True),
        ("Raw Data + Bias (alpha=0.01)", X_train, X_test, 0.01, True),
        ("Scaled Data + Tanpa Bias (alpha=0.01)", X_tr, X_te, 0.01, False),
        ("Scaled Data + Bias (alpha=0.01)", X_tr, X_te, 0.01, True),
    ]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for label, Xtr, Xte, alpha, use_bias in configs:
        model = ModularClassifier(learning_rate=alpha, n_iterations=300, fit_intercept=use_bias).fit(Xtr, y_train)
        acc = gd.accuracy(y_test.tolist(), model.predict(Xte).tolist())
        print(f"  {label:<38} | Cost={model.cost_history[-1]:.4f} | Acc Uji={acc:.4f}")
        ax.plot(model.cost_history, linewidth=2.0, label=label)
    ax.set_title("Eksperimen 2: Ablasi Feature Scaling dan Parameter Bias", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Iterasi (t)", fontsize=11)
    ax.set_ylabel("Binary Cross-Entropy Cost J(w, b)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Eksperimen Ablasi Scaling dan Bias.png", dpi=200)
    plt.close(fig)


def run_optimizer_exp(X_train, X_test, y_train, y_test) -> None:
    """Eksperimen 3: Perbandingan varian optimizer (Batch, L2, Mini-Batch, SGD, Momentum, Adam)."""
    print("\n[EKSPERIMEN 3] Perbandingan Optimizer & Regularisasi L2")
    X_tr, X_te = _scale_pair(X_train, X_test)
    configs = [
        ("Batch GD (lambda=0)", "batch", 0.05, 80, 0.0),
        ("Batch GD + L2 (lambda=10)", "batch", 0.05, 80, 10.0),
        ("Momentum (beta=0.9)", "momentum", 0.05, 80, 0.0),
        ("Adam (lr=0.05)", "adam", 0.05, 80, 0.0),
        ("Mini-Batch GD (bs=32)", "minibatch", 0.05, 80, 0.0),
        ("SGD (bs=1, lr=0.01)", "sgd", 0.01, 80, 0.0),
    ]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for label, opt, lr, iters, l2 in configs:
        model = ModularClassifier(learning_rate=lr, n_iterations=iters, optimizer=opt, lambda_l2=l2).fit(X_tr, y_train)
        acc = gd.accuracy(y_test.tolist(), model.predict(X_te).tolist())
        print(
            f"  {label:<27} | Cost={model.cost_history[-1]:.4f} | "
            f"||w||_2={gd.magnitude(model.weights):.4f} | Acc Uji={acc:.4f}"
        )
        ax.plot(model.cost_history, linewidth=2.0, label=label)
    ax.set_title("Eksperimen 3: Perbandingan Optimizer pada 80 Epoch", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Binary Cross-Entropy Cost J(w, b)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.5, ncol=2)
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Eksperimen Perbandingan Optimizer.png", dpi=200)
    plt.close(fig)


def run_threshold_exp(X_train, X_test, y_train, y_test) -> None:
    """Eksperimen 4: Analisis trade-off Precision, Recall, F1, dan Accuracy terhadap threshold."""
    print("\n[EKSPERIMEN 4] Tuning Threshold pada Dataset Imbalanced (90% vs 10%)")
    X_tr, X_te = _scale_pair(X_train, X_test)
    model = ModularClassifier(learning_rate=0.1, n_iterations=300).fit(X_tr, y_train)
    probs = model.predict_proba(X_te)
    y_true = y_test.tolist()

    thresholds = np.linspace(0.1, 0.9, 17)
    accs, precs, recs, f1s = [], [], [], []
    for th in thresholds:
        preds = (probs >= th).astype(int).tolist()
        accs.append(gd.accuracy(y_true, preds))
        precs.append(gd.precision(y_true, preds))
        recs.append(gd.recall(y_true, preds))
        f1s.append(gd.f1_score(y_true, preds))

    best_idx = int(np.argmax(f1s))
    print(f"  Threshold F1 Terbaik = {thresholds[best_idx]:.2f} | F1 = {f1s[best_idx]:.4f} | ROC AUC = {gd.roc_auc(y_true, probs.tolist()):.4f}")

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(thresholds, accs, marker="o", linewidth=2.0, label="Accuracy")
    ax.plot(thresholds, precs, marker="s", linewidth=2.0, label="Precision")
    ax.plot(thresholds, recs, marker="^", linewidth=2.0, label="Recall")
    ax.plot(thresholds, f1s, marker="d", linewidth=2.2, label="F1-Score")
    ax.axvline(0.5, color="#555555", linestyle="--", linewidth=1.2, label="Threshold Default (0.5)")
    ax.set_title("Eksperimen 4: Trade-off Metrik terhadap Threshold (Imbalanced)", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Threshold Klasifikasi", fontsize=11)
    ax.set_ylabel("Nilai Metrik", fontsize=11)
    ax.set_ylim(-0.04, 1.05)
    ax.legend(frameon=True, fontsize=9.5, loc="lower left")
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Eksperimen Threshold Imbalanced.png", dpi=200)
    plt.close(fig)


def run_nonlinear_exp(X_train, X_test, y_train, y_test) -> None:
    """Eksperimen 5: Memvisualisasikan batas keputusan linear pada data non-linear (two moons)."""
    print("\n[EKSPERIMEN 5] Batas Keputusan Linear pada Data Non-Linear (Two Moons)")
    X_tr, X_te = _scale_pair(X_train, X_test)
    model = ModularClassifier(learning_rate=0.1, n_iterations=300).fit(X_tr, y_train)
    acc = gd.accuracy(y_test.tolist(), model.predict(X_te).tolist())
    print(f"  Klasifikator Linear pada Two Moons | Accuracy Uji = {acc:.4f}")

    xx, yy = np.meshgrid(
        np.linspace(X_tr[:, 0].min() - 0.5, X_tr[:, 0].max() + 0.5, 160),
        np.linspace(X_tr[:, 1].min() - 0.5, X_tr[:, 1].max() + 0.5, 160),
    )
    grid_pts = np.c_[xx.ravel(), yy.ravel()]
    # Menggunakan prediksi matriks cepat dari parameter model terlatih untuk grid visualisasi 25.600 titik
    z_grid = np.clip(grid_pts @ np.asarray(model.weights, dtype=float) + model.bias, -500.0, 500.0)
    Z = (1.0 / (1.0 + np.exp(-z_grid))).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    contour_fill = ax.contourf(xx, yy, Z, levels=20, cmap="RdBu", alpha=0.6)
    ax.contour(xx, yy, Z, levels=[0.5], colors="#111111", linewidths=2.2)
    ax.scatter(X_te[:, 0], X_te[:, 1], c=y_test, cmap="RdBu", edgecolor="#111111", s=40)
    fig.colorbar(contour_fill, ax=ax, label="Probabilitas Prediksi P(y = 1 | x)")
    ax.set_title(f"Eksperimen 5: Batas Keputusan Linear pada Data Non-Linear (Acc = {acc:.2f})", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Fitur 1 (Terstandardisasi)", fontsize=11)
    ax.set_ylabel("Fitur 2 (Terstandardisasi)", fontsize=11)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Eksperimen Decision Boundary Nonlinear.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Menjalankan seluruh rangkaian 5 eksperimen modular secara berurutan."""
    datasets = generate_datasets(seed=42)
    run_learning_rate_exp(*datasets["linear"])
    run_ablation_exp(*datasets["linear"])
    run_optimizer_exp(*datasets["linear"])
    run_threshold_exp(*datasets["imbalanced"])
    run_nonlinear_exp(*datasets["nonlinear"])
    print(f"\nSeluruh eksperimen selesai. Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
