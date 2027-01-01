"""
Perbandingan Implementasi Gradient Descent Mandiri (lib/) melawan Pustaka Industri.

Skrip ini memvalidasi akurasi matematis dan kinerja waktu komputasi dari pustaka
Gradient Descent buatan sendiri (folder lib/) terhadap pustaka standar ilmiah
Python (scikit-learn dan scipy.optimize.minimize) pada dua masalah klasik:

1. LOGISTIC REGRESSION (Klasifikasi Biner dengan Regularisasi L2):
   RUMUS OBJEKTIF BERSAMA:
       J(w, b) = -(1/m) * sum[y_i ln(y_hat_i) + (1 - y_i) ln(1 - y_hat_i)] + (lambda / (2m)) * ||w||_2^2
   Dengan lambda = 1.0 dan C_sklearn = 1 / lambda = 1.0, fungsi objektif Manual GD,
   SciPy BFGS, dan Scikit-Learn LogisticRegression (L-BFGS) identik secara matematis.

2. LINEAR REGRESSION (Regresi Kuadrat Terkecil / Ordinary Least Squares):
   RUMUS OBJEKTIF BERSAMA:
       J_half(w, b) = (1 / (2m)) * sum[(w^T x_i + b - y_i)^2]
       nabla_w J    = (1/m) * X^T (y_hat - y),   dJ/db = (1/m) * sum(y_hat_i - y_i)
   Membandingkan Manual GD (lib/) melawan SciPy BFGS dan Scikit-Learn LinearRegression.
"""

import importlib
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, SGDClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

gd = importlib.import_module("LIBRARY - (Gradient Descent) Math Library")
plt.style.use("seaborn-v0_8-whitegrid")


def _split_and_scale(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.25, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Membagi data latih/uji serta menstandardisasi fitur memakai pustaka lib/."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_size)
    te, tr = idx[:n_test], idx[n_test:]
    X_tr_raw, X_te_raw = X[tr], X[te]
    means, stds = gd.fit_standardizer(X_tr_raw.tolist())
    X_tr = np.asarray(gd.transform_standardize(X_tr_raw.tolist(), means, stds), dtype=float)
    X_te = np.asarray(gd.transform_standardize(X_te_raw.tolist(), means, stds), dtype=float)
    return X_tr, X_te, y[tr], y[te]


def train_manual_logistic(
    X_list: List[List[float]],
    y_list: List[int],
    learning_rate: float = 0.5,
    n_iterations: int = 600,
    lambda_l2: float = 1.0,
) -> Tuple[List[float], float, List[float]]:
    """
    Melatih Logistic Regression dengan Batch Gradient Descent murni dari pustaka lib/.

    RUMUS MATEMATIS:
        dW, db = (1/m) X^T (sigma(Xw + b) - y) + (lambda/m) w,  (1/m) sum(y_hat - y)
        w_{t+1} = w_t - alpha * dW,   b_{t+1} = b_t - alpha * db
    """
    n_features = len(X_list[0])
    w = [0.0] * n_features
    b = 0.0
    history: List[float] = []

    for _ in range(n_iterations):
        y_pred = [gd.sigmoid(gd.dot(row, w) + b) for row in X_list]
        history.append(gd.binary_cross_entropy(y_list, y_pred, lambda_l2, w))
        dW, db = gd.compute_gradient_logistic(X_list, y_list, y_pred, lambda_l2, w)
        w, b = gd.gradient_descent_step(w, b, dW, db, learning_rate)
    return w, b, history


def train_manual_linear(
    X_list: List[List[float]],
    y_list: List[float],
    learning_rate: float = 0.2,
    n_iterations: int = 400,
) -> Tuple[List[float], float, List[float]]:
    """
    Melatih Linear Regression dengan Batch Gradient Descent murni dari pustaka lib/.

    RUMUS MATEMATIS:
        y_hat = X w + b
        dW, db = (1/m) X^T (y_hat - y),  (1/m) sum(y_hat - y)
        w_{t+1} = w_t - alpha * dW,      b_{t+1} = b_t - alpha * db
    """
    n_features = len(X_list[0])
    w = [0.0] * n_features
    b = 0.0
    history: List[float] = []

    for _ in range(n_iterations):
        y_pred = [gd.dot(row, w) + b for row in X_list]
        history.append(gd.mean_squared_error(y_list, y_pred))
        dW, db = gd.compute_gradient_linear(X_list, y_list, y_pred, 0.0, w)
        w, b = gd.gradient_descent_step(w, b, dW, db, learning_rate)
    return w, b, history


def compare_logistic_regression() -> None:
    """Bagian 1: Perbandingan Logistic Regression Manual GD vs SciPy BFGS vs Scikit-Learn."""
    print("=" * 84)
    print("BAGIAN 1: PERBANDINGAN LOGISTIC REGRESSION (Manual lib/ vs SciPy BFGS vs Scikit-Learn)")
    print("=" * 84)

    X_raw, y_raw = make_classification(
        n_samples=500, n_features=5, n_informative=4, n_redundant=1, class_sep=1.25, random_state=42
    )
    X_tr, X_te, y_tr, y_te = _split_and_scale(X_raw, y_raw, test_size=0.25, seed=42)
    X_tr_list, X_te_list = X_tr.tolist(), X_te.tolist()
    y_tr_list, y_te_list = y_tr.astype(int).tolist(), y_te.astype(int).tolist()
    lambda_l2 = 1.0
    m_tr, n_feat = X_tr.shape

    # 1) Manual Batch GD (pustaka lib/)
    t0 = time.perf_counter()
    w_man, b_man, hist_man = train_manual_logistic(
        X_tr_list, y_tr_list, learning_rate=0.5, n_iterations=600, lambda_l2=lambda_l2
    )
    time_man = (time.perf_counter() - t0) * 1000.0

    # 2) SciPy optimize.minimize (BFGS) pada fungsi objektif & gradien identik
    def scipy_obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        w_v, b_v = theta[:-1], theta[-1]
        z = np.clip(X_tr @ w_v + b_v, -500.0, 500.0)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-15
        p_c = np.clip(p, eps, 1.0 - eps)
        loss = -np.mean(y_tr * np.log(p_c) + (1.0 - y_tr) * np.log(1.0 - p_c)) + (lambda_l2 / (2.0 * m_tr)) * np.dot(w_v, w_v)
        err = p - y_tr
        grad_w = (X_tr.T @ err) / m_tr + (lambda_l2 / m_tr) * w_v
        grad_b = np.mean(err)
        return float(loss), np.append(grad_w, grad_b)

    t0 = time.perf_counter()
    res_bfgs = minimize(scipy_obj_and_grad, np.zeros(n_feat + 1), method="BFGS", jac=True, tol=1e-10)
    time_bfgs = (time.perf_counter() - t0) * 1000.0
    w_bfgs = res_bfgs.x[:-1].tolist()
    b_bfgs = float(res_bfgs.x[-1])

    # 3) Scikit-Learn LogisticRegression (L-BFGS, C = 1 / lambda_l2)
    t0 = time.perf_counter()
    sk_lr = LogisticRegression(C=1.0 / lambda_l2, solver="lbfgs", tol=1e-10, max_iter=2000)
    sk_lr.fit(X_tr, y_tr)
    time_sklr = (time.perf_counter() - t0) * 1000.0
    w_sklr = sk_lr.coef_[0].tolist()
    b_sklr = float(sk_lr.intercept_[0])

    # 4) Scikit-Learn SGDClassifier (log_loss + L2 dengan alpha = lambda_l2 / m)
    t0 = time.perf_counter()
    sk_sgd = SGDClassifier(
        loss="log_loss", penalty="l2", alpha=lambda_l2 / m_tr,
        max_iter=2000, tol=1e-6, random_state=42,
    )
    sk_sgd.fit(X_tr, y_tr)
    time_sgd = (time.perf_counter() - t0) * 1000.0
    w_sgd = sk_sgd.coef_[0].tolist()
    b_sgd = float(sk_sgd.intercept_[0])

    # Ringkasan perbandingan numerik
    methods = [
        ("Manual Batch GD (lib/)", w_man, b_man, time_man),
        ("SciPy minimize (BFGS)", w_bfgs, b_bfgs, time_bfgs),
        ("Sklearn LogisticRegression", w_sklr, b_sklr, time_sklr),
        ("Sklearn SGDClassifier", w_sgd, b_sgd, time_sgd),
    ]

    ref_theta = np.asarray(w_bfgs + [b_bfgs], dtype=float)
    print(f"{'Metode':<27} | {'Loss Train':>10} | {'Acc Uji':>8} | {'||dTheta||':>10} | {'Waktu (ms)':>10}")
    print("-" * 84)

    losses_ref: Dict[str, float] = {}
    for name, w_m, b_m, ms in methods:
        p_tr = [gd.sigmoid(gd.dot(row, w_m) + b_m) for row in X_tr_list]
        p_te = [gd.sigmoid(gd.dot(row, w_m) + b_m) for row in X_te_list]
        loss_tr = gd.binary_cross_entropy(y_tr_list, p_tr, lambda_l2, w_m)
        acc_te = gd.accuracy(y_te_list, [1 if p >= 0.5 else 0 for p in p_te])
        diff_norm = float(np.linalg.norm(np.asarray(w_m + [b_m]) - ref_theta))
        losses_ref[name] = loss_tr
        print(f"{name:<27} | {loss_tr:10.6f} | {acc_te:8.4f} | {diff_norm:10.2e} | {ms:10.2f}")

    print("\nDetail Koefisien [w1..w5, bias]:")
    for name, w_m, b_m, _ in methods:
        vals = ", ".join(f"{v:+.4f}" for v in (w_m + [b_m]))
        print(f"  {name:<27}: [{vals}]")

    # Visualisasi 1 (Terpisah): Konvergensi Loss Manual GD vs Garis Optimal SciPy/Sklearn
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(range(len(hist_man)), hist_man, color="#1f77b4", linewidth=2.3, label="Manual Batch GD (lib/)")
    ax.axhline(losses_ref["SciPy minimize (BFGS)"], color="#d62728", linestyle="--", linewidth=1.8, label=f"SciPy BFGS ({losses_ref['SciPy minimize (BFGS)']:.6f})")
    ax.axhline(losses_ref["Sklearn LogisticRegression"], color="#2ca02c", linestyle=":", linewidth=2.0, label=f"Sklearn L-BFGS ({losses_ref['Sklearn LogisticRegression']:.6f})")
    ax.set_title("Perbandingan Konvergensi Loss Logistic Regression: Manual vs Pustaka", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Iterasi Manual Batch GD (t)", fontsize=11)
    ax.set_ylabel("Fungsi Biaya BCE + L2  J(w, b)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.8)
    ax.grid(True, linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Perbandingan Konvergensi Manual vs Optimal.png", dpi=200)
    plt.close(fig)

    # Visualisasi 2 (Terpisah): Perbandingan Koefisien Bobot & Bias Logistic Regression
    param_labels = [f"w{j+1}" for j in range(n_feat)] + ["bias (b)"]
    x_pos = np.arange(len(param_labels))
    bar_w = 0.2
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for idx_m, ((name, w_m, b_m, _), col) in enumerate(zip(methods, colors)):
        offset = (idx_m - 1.5) * bar_w
        ax.bar(x_pos + offset, w_m + [b_m], width=bar_w, color=col, alpha=0.88, label=name)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_title("Perbandingan Bobot & Bias Logistic Regression (Manual vs Pustaka)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(param_labels, fontsize=10.5)
    ax.set_ylabel("Nilai Parameter Terlatih", fontsize=11)
    ax.legend(frameon=True, fontsize=9.2, ncol=2)
    ax.grid(True, axis="y", linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Perbandingan Bobot Logistic Regression.png", dpi=200)
    plt.close(fig)


def compare_linear_regression() -> None:
    """Bagian 2: Perbandingan Linear Regression Manual GD vs SciPy BFGS vs Scikit-Learn OLS."""
    print("\n" + "=" * 84)
    print("BAGIAN 2: PERBANDINGAN LINEAR REGRESSION (Manual lib/ vs SciPy BFGS vs Scikit-Learn)")
    print("=" * 84)

    X_raw, y_raw = make_regression(n_samples=400, n_features=4, noise=8.0, bias=3.5, random_state=42)
    X_tr, X_te, y_tr, y_te = _split_and_scale(X_raw, y_raw, test_size=0.25, seed=42)
    X_tr_list, X_te_list = X_tr.tolist(), X_te.tolist()
    y_tr_list, y_te_list = y_tr.tolist(), y_te.tolist()
    m_tr, n_feat = X_tr.shape

    # 1) Manual Batch GD (pustaka lib/)
    t0 = time.perf_counter()
    w_man, b_man, _ = train_manual_linear(X_tr_list, y_tr_list, learning_rate=0.2, n_iterations=400)
    time_man = (time.perf_counter() - t0) * 1000.0

    # 2) SciPy minimize (BFGS) pada Half-MSE identik
    def scipy_lin_obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        w_v, b_v = theta[:-1], theta[-1]
        err = (X_tr @ w_v + b_v) - y_tr
        loss = 0.5 * np.mean(err ** 2)
        grad_w = (X_tr.T @ err) / m_tr
        grad_b = np.mean(err)
        return float(loss), np.append(grad_w, grad_b)

    t0 = time.perf_counter()
    res_bfgs = minimize(scipy_lin_obj, np.zeros(n_feat + 1), method="BFGS", jac=True, tol=1e-12)
    time_bfgs = (time.perf_counter() - t0) * 1000.0
    w_bfgs = res_bfgs.x[:-1].tolist()
    b_bfgs = float(res_bfgs.x[-1])

    # 3) Scikit-Learn LinearRegression (OLS Eksak)
    t0 = time.perf_counter()
    sk_ols = LinearRegression()
    sk_ols.fit(X_tr, y_tr)
    time_ols = (time.perf_counter() - t0) * 1000.0
    w_ols = sk_ols.coef_.tolist()
    b_ols = float(sk_ols.intercept_)

    methods = [
        ("Manual Batch GD (lib/)", w_man, b_man, time_man),
        ("SciPy minimize (BFGS)", w_bfgs, b_bfgs, time_bfgs),
        ("Sklearn LinearRegression", w_ols, b_ols, time_ols),
    ]

    ref_theta = np.asarray(w_ols + [b_ols], dtype=float)
    y_te_mean = float(np.mean(y_te))
    ss_tot = float(np.sum((y_te - y_te_mean) ** 2))

    print(f"{'Metode':<27} | {'MSE Uji':>10} | {'R^2 Uji':>8} | {'||dTheta||':>10} | {'Waktu (ms)':>10}")
    print("-" * 84)
    for name, w_m, b_m, ms in methods:
        y_hat_te = [gd.dot(row, w_m) + b_m for row in X_te_list]
        mse_te = gd.mean_squared_error(y_te_list, y_hat_te)
        ss_res = sum((yp - yt) ** 2 for yp, yt in zip(y_hat_te, y_te_list))
        r2_te = 1.0 - (ss_res / ss_tot)
        diff_norm = float(np.linalg.norm(np.asarray(w_m + [b_m]) - ref_theta))
        print(f"{name:<27} | {mse_te:10.4f} | {r2_te:8.5f} | {diff_norm:10.2e} | {ms:10.2f}")

    # Visualisasi 3 (Terpisah): Perbandingan Bobot & Bias Linear Regression
    param_labels = [f"w{j+1}" for j in range(n_feat)] + ["bias (b)"]
    x_pos = np.arange(len(param_labels))
    bar_w = 0.25
    colors = ["#1f77b4", "#d62728", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for idx_m, ((name, w_m, b_m, _), col) in enumerate(zip(methods, colors)):
        offset = (idx_m - 1.0) * bar_w
        ax.bar(x_pos + offset, w_m + [b_m], width=bar_w, color=col, alpha=0.88, label=name)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_title("Perbandingan Koefisien Linear Regression: Manual GD vs SciPy vs Sklearn", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(param_labels, fontsize=10.5)
    ax.set_ylabel("Nilai Koefisien Terlatih", fontsize=11)
    ax.legend(frameon=True, fontsize=9.8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.65)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Perbandingan Bobot Linear Regression.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Menjalankan seluruh perbandingan Logistic Regression dan Linear Regression."""
    compare_logistic_regression()
    compare_linear_regression()
    print(f"\nVisualisasi perbandingan tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
