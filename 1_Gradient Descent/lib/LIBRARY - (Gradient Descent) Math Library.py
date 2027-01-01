"""Pustaka Matematis Mandiri: Regresi Linear dan Optimasi Gradient Descent.

Menyediakan implementasi matematis dari nol untuk konversi satuan harga emas,
normalisasi Z-score, fungsi biaya Mean Squared Error (MSE), perhitungan gradien
analitik dan beda hingga, optimizer Batch Gradient Descent, Momentum, dan Adam,
metrik evaluasi regresi (MSE, RMSE, MAE, R^2), deteksi outlier IQR, serta
minimisasi fungsi matematis umum 1D dan N-dimensi.

RUMUS MATEMATIS:
- Konversi Harga Emas:
    Harga_{Rp/gram} = (Harga_{USD/oz} * Kurs_{USD/IDR}) / 31.1035
- Normalisasi Z-Score:
    x_norm = (x - mean(x)) / std(x)
- Model Regresi Linear:
    y_hat = w * x + b
- Mean Squared Error (MSE):
    MSE = (1 / n) * sum_{i=1}^n (y_i - y_hat_i)^2
- Gradien MSE terhadap Bobot dan Bias:
    dMSE/dw = (2 / n) * sum_{i=1}^n (y_hat_i - y_i) * x_i
    dMSE/db = (2 / n) * sum_{i=1}^n (y_hat_i - y_i)
- Pembaruan Gradient Descent:
    w <- w - alpha * (dMSE/dw)
    b <- b - alpha * (dMSE/db)
- Koefisien Determinasi (R^2):
    R^2 = 1 - sum(y_i - y_hat_i)^2 / sum(y_i - mean(y))^2
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

TROY_OUNCE_IN_GRAMS = 31.1035


def _validate_non_empty(values: Sequence[float], name: str = "values") -> None:
    """Memastikan barisan angka tidak kosong."""
    if len(values) == 0:
        raise ValueError(f"Parameter '{name}' tidak boleh kosong.")


def _validate_same_length(a: Sequence[float], b: Sequence[float], name_a: str, name_b: str) -> None:
    """Memastikan dua barisan memiliki panjang yang sama dan tidak kosong."""
    _validate_non_empty(a, name_a)
    if len(a) != len(b):
        raise ValueError(f"Panjang '{name_a}' ({len(a)}) harus sama dengan '{name_b}' ({len(b)}).")


def usd_oz_to_idr_gram(price_usd_oz: float, usd_idr_rate: float) -> float:
    """Mengonversi harga emas dari USD per troy ounce menjadi Rupiah per gram.

    RUMUS MATEMATIS:
        Harga_{Rp/gram} = (Harga_{USD/oz} * Kurs_{USD/IDR}) / 31.1035
    """
    if price_usd_oz < 0.0 or usd_idr_rate <= 0.0:
        raise ValueError("Harga USD/oz tidak boleh negatif dan kurs USD/IDR harus positif.")
    return (price_usd_oz * usd_idr_rate) / TROY_OUNCE_IN_GRAMS


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Menghitung hasil kali titik (dot product) dua vektor: sum(a_i * b_i)."""
    _validate_same_length(a, b, "a", "b")
    return sum(float(x) * float(y) for x, y in zip(a, b))


def add(a: Sequence[float], b: Sequence[float]) -> List[float]:
    """Menjumlahkan dua vektor secara elemen demi elemen."""
    _validate_same_length(a, b, "a", "b")
    return [float(x) + float(y) for x, y in zip(a, b)]


def subtract(a: Sequence[float], b: Sequence[float]) -> List[float]:
    """Mengurangkan dua vektor secara elemen demi elemen (a - b)."""
    _validate_same_length(a, b, "a", "b")
    return [float(x) - float(y) for x, y in zip(a, b)]


def multiply_scalar(scalar: float, vec: Sequence[float]) -> List[float]:
    """Mengalikan setiap elemen vektor dengan skalar."""
    _validate_non_empty(vec, "vec")
    return [float(scalar) * float(x) for x in vec]


def magnitude(vec: Sequence[float]) -> float:
    """Menghitung norma Euclidean ||v||_2 = sqrt(sum(v_i^2))."""
    _validate_non_empty(vec, "vec")
    return math.sqrt(sum(float(x) * float(x) for x in vec))


def compute_mean(values: Sequence[float]) -> float:
    """Menghitung rata-rata aritmetika: x_bar = (1 / n) * sum(x_i)."""
    _validate_non_empty(values, "values")
    return sum(float(v) for v in values) / len(values)


def compute_std(values: Sequence[float], ddof: int = 0) -> float:
    """Menghitung standar deviasi: sigma = sqrt((1 / (n - ddof)) * sum((x_i - x_bar)^2))."""
    _validate_non_empty(values, "values")
    n = len(values)
    if n - ddof <= 0:
        raise ValueError("Jumlah data harus lebih besar dari ddof.")
    mean_val = compute_mean(values)
    variance = sum((float(v) - mean_val) ** 2 for v in values) / (n - ddof)
    return math.sqrt(variance)


def zscore_fit(values: Sequence[float], ddof: int = 0) -> Tuple[float, float]:
    """Mengestimasi parameter normalisasi Z-score (rata-rata dan standar deviasi)."""
    mean_val = compute_mean(values)
    std_val = compute_std(values, ddof=ddof)
    if std_val <= 1e-15:
        raise ValueError("Standar deviasi mendekati nol sehingga Z-score tidak terdefinisi.")
    return mean_val, std_val


def zscore_transform(values: Sequence[float], mean_val: float, std_val: float) -> List[float]:
    """Menerapkan transformasi Z-score: x_norm = (x - mean) / std."""
    _validate_non_empty(values, "values")
    if std_val <= 1e-15:
        raise ValueError("Standar deviasi harus bernilai positif.")
    return [(float(v) - mean_val) / std_val for v in values]


def zscore_inverse(values_norm: Sequence[float], mean_val: float, std_val: float) -> List[float]:
    """Mengembalikan nilai ternormalisasi ke skala asli: x = x_norm * std + mean."""
    _validate_non_empty(values_norm, "values_norm")
    return [float(v) * std_val + mean_val for v in values_norm]


def detect_iqr_outliers(values: Sequence[float], factor: float = 1.5) -> Dict[str, object]:
    """Mendeteksi pencilan (outlier) dengan batas Tukey IQR [Q1 - 1.5*IQR, Q3 + 1.5*IQR]."""
    _validate_non_empty(values, "values")
    sorted_vals = sorted(float(v) for v in values)
    n = len(sorted_vals)

    def _percentile(p: float) -> float:
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - lo
        return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac

    q1 = _percentile(0.25)
    q3 = _percentile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    outlier_indices = [i for i, v in enumerate(values) if float(v) < lower or float(v) > upper]
    return {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower,
        "upper_bound": upper,
        "outlier_indices": outlier_indices,
    }


def predict_linear_1d(x_vals: Sequence[float], w: float, b: float) -> List[float]:
    """Menghitung prediksi regresi linear 1 variabel: y_hat_i = w * x_i + b."""
    _validate_non_empty(x_vals, "x_vals")
    return [w * float(x) + b for x in x_vals]


def predict_linear_nd(X: Sequence[Sequence[float]], weights: Sequence[float], bias: float) -> List[float]:
    """Menghitung prediksi regresi linear multivariabel: y_hat_i = w^T x_i + b."""
    _validate_non_empty(X, "X")
    return [dot(x_row, weights) + bias for x_row in X]


def mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Menghitung Mean Squared Error: MSE = (1 / n) * sum((y_i - y_hat_i)^2)."""
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    n = len(y_true)
    return sum((float(yt) - float(yp)) ** 2 for yt, yp in zip(y_true, y_pred)) / n


def root_mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Menghitung Root Mean Squared Error: RMSE = sqrt(MSE)."""
    return math.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Menghitung Mean Absolute Error: MAE = (1 / n) * sum(|y_i - y_hat_i|)."""
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    n = len(y_true)
    return sum(abs(float(yt) - float(yp)) for yt, yp in zip(y_true, y_pred)) / n


def r2_score_manual(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Menghitung koefisien determinasi R^2 = 1 - SSE / SST."""
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    y_mean = compute_mean(y_true)
    sse = sum((float(yt) - float(yp)) ** 2 for yt, yp in zip(y_true, y_pred))
    sst = sum((float(yt) - y_mean) ** 2 for yt in y_true)
    if sst <= 1e-15:
        return 1.0 if sse <= 1e-15 else 0.0
    return 1.0 - (sse / sst)


def compute_linear_gradients_1d(
    x_vals: Sequence[float],
    y_true: Sequence[float],
    y_pred: Sequence[float],
    lambda_l2: float = 0.0,
    w: float = 0.0,
) -> Tuple[float, float]:
    """Menghitung gradien MSE regresi linear 1 variabel terhadap bobot w dan bias b.

    RUMUS MATEMATIS:
        dMSE/dw = (2 / n) * sum((y_hat_i - y_i) * x_i) + (2 * lambda / n) * w
        dMSE/db = (2 / n) * sum(y_hat_i - y_i)
    """
    _validate_same_length(x_vals, y_true, "x_vals", "y_true")
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    n = len(x_vals)
    errors = [float(yp) - float(yt) for yp, yt in zip(y_pred, y_true)]
    dw = (2.0 / n) * sum(err * float(x) for err, x in zip(errors, x_vals))
    if lambda_l2 > 0.0:
        dw += (2.0 * lambda_l2 / n) * w
    db = (2.0 / n) * sum(errors)
    return dw, db


def compute_linear_gradients_nd(
    X: Sequence[Sequence[float]],
    y_true: Sequence[float],
    y_pred: Sequence[float],
    lambda_l2: float = 0.0,
    weights: Optional[Sequence[float]] = None,
) -> Tuple[List[float], float]:
    """Menghitung gradien MSE regresi linear multivariabel terhadap vektor bobot dan bias."""
    _validate_same_length(X, y_true, "X", "y_true")
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    n = len(X)
    d = len(X[0])
    if d == 0:
        raise ValueError("Matriks fitur X harus memiliki minimal 1 kolom.")
    errors = [float(yp) - float(yt) for yp, yt in zip(y_pred, y_true)]
    dW = [0.0] * d
    for row, err in zip(X, errors):
        if len(row) != d:
            raise ValueError("Seluruh baris pada X harus memiliki jumlah kolom yang sama.")
        for j in range(d):
            dW[j] += err * float(row[j])
    dW = [(2.0 / n) * g for g in dW]
    if lambda_l2 > 0.0 and weights is not None:
        dW = [g + (2.0 * lambda_l2 / n) * float(w_j) for g, w_j in zip(dW, weights)]
    db = (2.0 / n) * sum(errors)
    return dW, db


def gradient_descent_step_1d(
    w: float, b: float, dw: float, db: float, learning_rate: float
) -> Tuple[float, float]:
    """Melakukan satu langkah pembaruan parameter regresi linear 1D dengan Gradient Descent."""
    if learning_rate <= 0.0:
        raise ValueError("Learning rate harus bernilai positif.")
    return w - learning_rate * dw, b - learning_rate * db


def gradient_descent_step(
    W: Sequence[float], b: float, dW: Sequence[float], db: float, learning_rate: float
) -> Tuple[List[float], float]:
    """Melakukan satu langkah pembaruan parameter vektor W dan skalar b."""
    if learning_rate <= 0.0:
        raise ValueError("Learning rate harus bernilai positif.")
    return subtract(W, multiply_scalar(learning_rate, dW)), b - learning_rate * db


def momentum_step(
    W: Sequence[float],
    b: float,
    dW: Sequence[float],
    db: float,
    v_W: Sequence[float],
    v_b: float,
    learning_rate: float,
    beta: float = 0.9,
) -> Tuple[List[float], float, List[float], float]:
    """Melakukan pembaruan parameter menggunakan Gradient Descent dengan Momentum.

    RUMUS MATEMATIS:
        v_t = beta * v_{t-1} + (1 - beta) * grad_t
        theta_t = theta_{t-1} - alpha * v_t
    """
    if learning_rate <= 0.0:
        raise ValueError("Learning rate harus bernilai positif.")
    if not (0.0 <= beta < 1.0):
        raise ValueError("Koefisien momentum beta harus berada di [0, 1).")
    v_W_new = add(multiply_scalar(beta, v_W), multiply_scalar(1.0 - beta, dW))
    v_b_new = beta * v_b + (1.0 - beta) * db
    W_new = subtract(W, multiply_scalar(learning_rate, v_W_new))
    b_new = b - learning_rate * v_b_new
    return W_new, b_new, v_W_new, v_b_new


def adam_step(
    W: Sequence[float],
    b: float,
    dW: Sequence[float],
    db: float,
    m_W: Sequence[float],
    m_b: float,
    v_W: Sequence[float],
    v_b: float,
    t: int,
    learning_rate: float = 0.05,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> Tuple[List[float], float, List[float], float, List[float], float]:
    """Melakukan pembaruan parameter menggunakan optimizer Adam (Adaptive Moment Estimation)."""
    if learning_rate <= 0.0 or t <= 0:
        raise ValueError("Learning rate dan langkah t harus bernilai positif.")
    m_W_new = [beta1 * float(mw) + (1.0 - beta1) * float(dw) for mw, dw in zip(m_W, dW)]
    m_b_new = beta1 * m_b + (1.0 - beta1) * db
    v_W_new = [beta2 * float(vw) + (1.0 - beta2) * (float(dw) ** 2) for vw, dw in zip(v_W, dW)]
    v_b_new = beta2 * v_b + (1.0 - beta2) * (db ** 2)

    b1_corr = 1.0 - beta1 ** t
    b2_corr = 1.0 - beta2 ** t
    W_new = [
        float(w) - learning_rate * (mw / b1_corr) / (math.sqrt(vw / b2_corr) + eps)
        for w, mw, vw in zip(W, m_W_new, v_W_new)
    ]
    b_new = b - learning_rate * (m_b_new / b1_corr) / (math.sqrt(v_b_new / b2_corr) + eps)
    return W_new, b_new, m_W_new, m_b_new, v_W_new, v_b_new


def train_linear_regression_gd(
    x_vals: Sequence[float],
    y_vals: Sequence[float],
    learning_rate: float = 0.05,
    epochs: int = 1000,
    w_init: float = 0.0,
    b_init: float = 0.0,
    lambda_l2: float = 0.0,
    tol: Optional[float] = None,
) -> Tuple[float, float, List[float]]:
    """Melatih model regresi linear 1 variabel menggunakan Batch Gradient Descent.

    Mengembalikan tuple `(w, b, loss_history)` di mana `loss_history` mencatat
    nilai MSE pada setiap iterasi.
    """
    _validate_same_length(x_vals, y_vals, "x_vals", "y_vals")
    if epochs <= 0:
        raise ValueError("Jumlah epochs harus positif.")
    if learning_rate <= 0.0:
        raise ValueError("Learning rate harus positif.")

    w = float(w_init)
    b = float(b_init)
    loss_history: List[float] = []

    for _ in range(epochs):
        y_pred = predict_linear_1d(x_vals, w, b)
        dw, db = compute_linear_gradients_1d(x_vals, y_vals, y_pred, lambda_l2=lambda_l2, w=w)
        w, b = gradient_descent_step_1d(w, b, dw, db, learning_rate)
        updated_pred = predict_linear_1d(x_vals, w, b)
        loss = mean_squared_error(y_vals, updated_pred)
        if not math.isfinite(loss):
            loss_history.append(float("inf"))
            break
        loss_history.append(loss)
        if tol is not None and math.hypot(dw, db) < tol:
            break

    return w, b, loss_history


def numerical_gradient_1d(f: Callable[[float], float], x: float, h: float = 1e-6) -> float:
    """Menghitung turunan pertama fungsi 1D secara numerik via beda pusat."""
    if h <= 0.0:
        raise ValueError("Ukuran langkah h harus positif.")
    return (f(x + h) - f(x - h)) / (2.0 * h)


def numerical_gradient(f: Callable[[Sequence[float]], float], x: Sequence[float], h: float = 1e-6) -> List[float]:
    """Menghitung gradien fungsi multivariabel secara numerik via beda pusat."""
    _validate_non_empty(x, "x")
    if h <= 0.0:
        raise ValueError("Ukuran langkah h harus positif.")
    grad = []
    x_list = [float(v) for v in x]
    for i in range(len(x_list)):
        xp = x_list.copy()
        xm = x_list.copy()
        xp[i] += h
        xm[i] -= h
        grad.append((f(xp) - f(xm)) / (2.0 * h))
    return grad


def minimize_1d(
    f: Callable[[float], float],
    grad_f: Optional[Callable[[float], float]],
    x0: float,
    learning_rate: float = 0.1,
    n_iterations: int = 50,
    tol: float = 1e-10,
) -> Dict[str, object]:
    """Meminimalkan fungsi skalar f(x) menggunakan pembaruan x_{t+1} = x_t - alpha * f'(x_t)."""
    if learning_rate <= 0.0 or n_iterations <= 0:
        raise ValueError("Learning rate dan n_iterations harus bernilai positif.")
    x = float(x0)
    x_history = [x]
    f_history = [float(f(x))]

    for _ in range(n_iterations):
        g = grad_f(x) if grad_f is not None else numerical_gradient_1d(f, x)
        if not math.isfinite(g) or abs(x) > 1e12:
            break
        x = x - learning_rate * g
        fx = float(f(x))
        x_history.append(x)
        f_history.append(fx)
        if not math.isfinite(fx) or abs(g) < tol:
            break

    return {
        "x_opt": x_history[-1],
        "f_opt": f_history[-1],
        "x_history": x_history,
        "f_history": f_history,
        "iterations": len(x_history) - 1,
    }


def minimize_nd(
    f: Callable[[Sequence[float]], float],
    grad_f: Optional[Callable[[Sequence[float]], Sequence[float]]],
    x0: Sequence[float],
    learning_rate: float = 0.05,
    n_iterations: int = 100,
    optimizer: str = "gd",
    beta: float = 0.9,
    beta1: float = 0.9,
    beta2: float = 0.999,
    tol: float = 1e-10,
) -> Dict[str, object]:
    """Meminimalkan fungsi multivariabel f(x) dengan GD, Momentum, atau Adam."""
    _validate_non_empty(x0, "x0")
    if learning_rate <= 0.0 or n_iterations <= 0:
        raise ValueError("Learning rate dan n_iterations harus bernilai positif.")

    x = [float(v) for v in x0]
    dim = len(x)
    m_v = [0.0] * dim
    v_v = [0.0] * dim
    x_history = [x.copy()]
    f_history = [float(f(x))]

    for t in range(1, n_iterations + 1):
        g = list(grad_f(x)) if grad_f is not None else numerical_gradient(f, x)
        if magnitude(g) < tol:
            break
        if optimizer == "gd":
            x = subtract(x, multiply_scalar(learning_rate, g))
        elif optimizer == "momentum":
            x, _, m_v, _ = momentum_step(x, 0.0, g, 0.0, m_v, 0.0, learning_rate, beta=beta)
        elif optimizer == "adam":
            x, _, m_v, _, v_v, _ = adam_step(
                x, 0.0, g, 0.0, m_v, 0.0, v_v, 0.0, t=t,
                learning_rate=learning_rate, beta1=beta1, beta2=beta2,
            )
        else:
            raise ValueError(f"Optimizer tidak dikenal: '{optimizer}'.")
        fx = float(f(x))
        x_history.append(x.copy())
        f_history.append(fx)
        if not math.isfinite(fx):
            break

    return {
        "x_opt": x_history[-1],
        "f_opt": f_history[-1],
        "x_history": x_history,
        "f_history": f_history,
        "iterations": len(x_history) - 1,
    }
