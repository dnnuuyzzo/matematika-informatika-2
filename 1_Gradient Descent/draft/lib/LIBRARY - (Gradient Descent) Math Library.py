"""
Pustaka Matematika Inti untuk Optimisasi Gradient Descent (Python Murni).

Modul ini mengimplementasikan operasi aljabar linear, standardisasi fitur,
fungsi aktivasi beserta turunannya, fungsi biaya (Binary Cross-Entropy dan MSE),
perhitungan gradien analitik maupun numerik, algoritma pembaruan parameter
(Batch GD, SGD, Momentum, Adam), solver optimisasi umum 1D/ND, serta metrik
evaluasi klasifikasi biner tanpa ketergantungan pustaka eksternal.

RUMUS MATEMATIS UTAMA:
- Standardisasi Z-score : z_ij = (x_ij - mu_j) / sigma_j
- Fungsi Sigmoid        : sigma(z) = 1 / (1 + exp(-z)), sigma'(z) = sigma(z)(1 - sigma(z))
- Binary Cross-Entropy  : J(w, b) = -(1/m) * sum[y_i ln(y_hat_i) + (1-y_i) ln(1-y_hat_i)]
                                    + (lambda / (2m)) * ||w||_2^2
- Mean Squared Error    : J_MSE(w, b) = (1/m) * sum[(y_hat_i - y_i)^2]
- Gradien Logistik/Lin. : nabla_w J = (1/m) * X^T (y_hat - y) + (lambda/m) * w
                          dJ/db     = (1/m) * sum(y_hat_i - y_i)
- Pembaruan Batch/SGD   : theta_{t+1} = theta_t - alpha * g_t
- Pembaruan Momentum    : v_t = beta * v_{t-1} + (1 - beta) * g_t
                          theta_{t+1} = theta_t - alpha * v_t
- Pembaruan Adam        : m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
                          v_t = beta2 * v_{t-1} + (1 - beta2) * (g_t^2)
                          m_hat_t = m_t / (1 - beta1^t), v_hat_t = v_t / (1 - beta2^t)
                          theta_{t+1} = theta_t - alpha * m_hat_t / (sqrt(v_hat_t) + eps)
"""

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple


# ============================================================================
# 1. VALIDASI INPUT INTERNAL
# ============================================================================

def _validate_same_length(a: Sequence[float], b: Sequence[float], name_a: str = "a", name_b: str = "b") -> None:
    """Memastikan dua vektor memiliki panjang yang identik."""
    if len(a) != len(b):
        raise ValueError(
            f"Panjang vektor tidak sama: len({name_a})={len(a)} != len({name_b})={len(b)}."
        )


def _validate_matrix(matrix: Sequence[Sequence[float]], name: str = "matrix", allow_empty: bool = False) -> None:
    """Memastikan matriks berbentuk persegi panjang valid (jumlah kolom konsisten)."""
    if not matrix:
        if allow_empty:
            return
        raise ValueError(f"{name} tidak boleh kosong.")
    n_cols = len(matrix[0])
    if n_cols == 0:
        raise ValueError(f"Baris pertama {name} tidak boleh kosong.")
    for idx, row in enumerate(matrix):
        if len(row) != n_cols:
            raise ValueError(
                f"Jumlah kolom {name} tidak konsisten pada baris {idx}: {len(row)} != {n_cols}."
            )


def _validate_positive(value: float, name: str) -> None:
    """Memastikan parameter skalar bernilai positif (> 0)."""
    if value <= 0.0:
        raise ValueError(f"Parameter {name} harus bernilai positif (> 0), diterima: {value}.")


# ============================================================================
# 2. OPERASI VEKTOR, MATRIKS, DAN STANDARDISASI FITUR
# ============================================================================

def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """
    Menghitung hasil kali titik (dot product) antara dua vektor berdimensi sama.

    RUMUS MATEMATIS:
        a . b = sum_{i=1}^{n} (a_i * b_i)
    """
    _validate_same_length(a, b, "a", "b")
    # Rumus: sum(a_i * b_i)
    return float(sum(x * y for x, y in zip(a, b)))


def add(a: Sequence[float], b: Sequence[float]) -> List[float]:
    """
    Menjumlahkan dua vektor secara elemen demi elemen.

    RUMUS MATEMATIS:
        (a + b)_i = a_i + b_i
    """
    _validate_same_length(a, b, "a", "b")
    return [float(x + y) for x, y in zip(a, b)]


def subtract(a: Sequence[float], b: Sequence[float]) -> List[float]:
    """
    Mengurangkan vektor b dari vektor a secara elemen demi elemen.

    RUMUS MATEMATIS:
        (a - b)_i = a_i - b_i
    """
    _validate_same_length(a, b, "a", "b")
    return [float(x - y) for x, y in zip(a, b)]


def multiply_scalar(scalar: float, vec: Sequence[float]) -> List[float]:
    """
    Mengalikan setiap komponen vektor dengan konstanta skalar.

    RUMUS MATEMATIS:
        (c * v)_i = c * v_i
    """
    return [float(scalar * x) for x in vec]


def multiply_elementwise(a: Sequence[float], b: Sequence[float]) -> List[float]:
    """
    Menghitung perkalian Hadamard (elemen demi elemen) dua vektor.

    RUMUS MATEMATIS:
        (a (o) b)_i = a_i * b_i
    """
    _validate_same_length(a, b, "a", "b")
    return [float(x * y) for x, y in zip(a, b)]


def magnitude(vec: Sequence[float]) -> float:
    """
    Menghitung norma Euclidean (L2) dari sebuah vektor.

    RUMUS MATEMATIS:
        ||v||_2 = sqrt(sum_{i=1}^{n} v_i^2)
    """
    # Rumus: ||v||_2 = sqrt(sum(v_i^2))
    return math.sqrt(sum(x * x for x in vec))


def normalize(vec: Sequence[float]) -> List[float]:
    """
    Menormalisasi vektor menjadi vektor satuan dengan norma L2 = 1.

    RUMUS MATEMATIS:
        v_hat = v / ||v||_2   (jika ||v||_2 > 0, selain itu vektor nol)
    """
    mag = magnitude(vec)
    return [float(x / mag) for x in vec] if mag > 0.0 else [0.0] * len(vec)


def transpose(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    """
    Menghitung transpos matriks A berukuran m x n menjadi A^T berukuran n x m.

    RUMUS MATEMATIS:
        (A^T)_{j, i} = A_{i, j}
    """
    if not matrix or not matrix[0]:
        return []
    _validate_matrix(matrix, "matrix")
    return [[float(val) for val in col] for col in zip(*matrix)]


def matmul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> List[List[float]]:
    """
    Menghitung perkalian dua matriks A (m x k) dan B (k x p) menjadi C (m x p).

    RUMUS MATEMATIS:
        C_{i, j} = sum_{r=1}^{k} A_{i, r} * B_{r, j}
    """
    _validate_matrix(A, "A")
    _validate_matrix(B, "B")
    if len(A[0]) != len(B):
        raise ValueError(f"Dimensi matriks tidak cocok: kolom A ({len(A[0])}) != baris B ({len(B)}).")
    Bt = transpose(B)
    return [[dot(row_a, col_b) for col_b in Bt] for row_a in A]


def matvec(A: Sequence[Sequence[float]], x: Sequence[float]) -> List[float]:
    """
    Menghitung perkalian matriks A (m x n) dengan vektor x (n).

    RUMUS MATEMATIS:
        (A * x)_i = sum_{j=1}^{n} A_{i, j} * x_j
    """
    _validate_matrix(A, "A")
    if len(A[0]) != len(x):
        raise ValueError(f"Dimensi matriks-vektor tidak cocok: kolom A ({len(A[0])}) != len(x) ({len(x)}).")
    return [dot(row, x) for row in A]


def row_means(matrix: Sequence[Sequence[float]]) -> List[float]:
    """
    Menghitung rata-rata tiap kolom fitur dari matriks sampel X (m x n).

    RUMUS MATEMATIS:
        mu_j = (1 / m) * sum_{i=1}^{m} X_{i, j}
    """
    if not matrix:
        return []
    _validate_matrix(matrix, "matrix")
    m = len(matrix)
    return [sum(col) / m for col in transpose(matrix)]


def col_means(matrix: Sequence[Sequence[float]]) -> List[float]:
    """
    Menghitung rata-rata elemen pada setiap baris matriks X (m x n).

    RUMUS MATEMATIS:
        mean_i = (1 / n) * sum_{j=1}^{n} X_{i, j}
    """
    return [sum(row) / len(row) if row else 0.0 for row in matrix]


def fit_standardizer(matrix: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
    """
    Menghitung parameter rata-rata (mu) dan simpangan baku (sigma) per kolom fitur.

    RUMUS MATEMATIS:
        mu_j    = (1 / m) * sum_{i=1}^{m} x_{i, j}
        sigma_j = sqrt((1 / m) * sum_{i=1}^{m} (x_{i, j} - mu_j)^2)
    """
    _validate_matrix(matrix, "matrix")
    m = len(matrix)
    means = row_means(matrix)
    cols = transpose(matrix)
    stds: List[float] = []
    for col, mean in zip(cols, means):
        variance = sum((x - mean) ** 2 for x in col) / m
        std = math.sqrt(variance)
        stds.append(std if std > 1e-15 else 1.0)
    return means, stds


def transform_standardize(
    matrix: Sequence[Sequence[float]],
    means: Sequence[float],
    stds: Sequence[float],
) -> List[List[float]]:
    """
    Menerapkan transformasi Z-score pada matriks data menggunakan mu dan sigma yang diberikan.

    RUMUS MATEMATIS:
        z_{i, j} = (x_{i, j} - mu_j) / sigma_j
    """
    _validate_matrix(matrix, "matrix")
    n_cols = len(matrix[0])
    if len(means) != n_cols or len(stds) != n_cols:
        raise ValueError(
            f"Jumlah parameter standardisasi ({len(means)}, {len(stds)}) harus sama dengan jumlah fitur ({n_cols})."
        )
    for idx, s in enumerate(stds):
        if s <= 0.0:
            raise ValueError(f"Simpangan baku pada fitur {idx} harus positif, diterima: {s}.")
    # Rumus: z = (x - mu) / sigma
    return [[(row[j] - means[j]) / stds[j] for j in range(n_cols)] for row in matrix]


def standardize(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    """
    Menstandardisasi setiap kolom fitur dalam matriks menjadi rata-rata 0 dan varians 1.

    RUMUS MATEMATIS:
        z_{i, j} = (x_{i, j} - mu_j) / sigma_j
    """
    if not matrix:
        return []
    _validate_matrix(matrix, "matrix")
    if len(matrix) == 1:
        return [[float(val) for val in matrix[0]]]
    means, stds = fit_standardizer(matrix)
    return transform_standardize(matrix, means, stds)


# ============================================================================
# 3. FUNGSI AKTIVASI DAN TURUNANNYA
# ============================================================================

def sigmoid(z: float) -> float:
    """
    Menghitung fungsi aktivasi logistik (sigmoid) dengan proteksi overflow eksponensial.

    RUMUS MATEMATIS:
        sigma(z) = 1 / (1 + e^(-z))
    """
    z_clipped = max(min(float(z), 500.0), -500.0)
    # Rumus: sigma(z) = 1 / (1 + exp(-z))
    return 1.0 / (1.0 + math.exp(-z_clipped))


def sigmoid_derivative(z: float) -> float:
    """
    Menghitung turunan pertama fungsi sigmoid terhadap skor linear z.

    RUMUS MATEMATIS:
        sigma'(z) = sigma(z) * (1 - sigma(z))
    """
    s = sigmoid(z)
    # Rumus: d/dz [sigma(z)] = sigma(z) * (1 - sigma(z))
    return s * (1.0 - s)


def relu(z: float) -> float:
    """
    Menghitung fungsi aktivasi Rectified Linear Unit (ReLU).

    RUMUS MATEMATIS:
        ReLU(z) = max(0, z)
    """
    return float(max(0.0, z))


def relu_derivative(z: float) -> float:
    """
    Menghitung turunan sub-gradien fungsi aktivasi ReLU.

    RUMUS MATEMATIS:
        ReLU'(z) = 1 jika z > 0, dan 0 jika z <= 0
    """
    return 1.0 if z > 0.0 else 0.0


def tanh(z: float) -> float:
    """
    Menghitung fungsi aktivasi tangen hiperbolik (tanh).

    RUMUS MATEMATIS:
        tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))
    """
    return math.tanh(float(z))


def tanh_derivative(z: float) -> float:
    """
    Menghitung turunan pertama fungsi aktivasi tanh.

    RUMUS MATEMATIS:
        tanh'(z) = 1 - tanh^2(z)
    """
    t = math.tanh(float(z))
    # Rumus: d/dz [tanh(z)] = 1 - tanh(z)^2
    return 1.0 - t * t


# ============================================================================
# 4. FUNGSI BIAYA (LOSS FUNCTIONS) DAN TURUNANNYA
# ============================================================================

def binary_cross_entropy(
    y_true: Sequence[int],
    y_pred: Sequence[float],
    lambda_l2: float = 0.0,
    weights: Optional[Sequence[float]] = None,
) -> float:
    """
    Menghitung Binary Cross-Entropy (Log Loss) beserta penalti regularisasi L2 opsional.

    RUMUS MATEMATIS:
        J(w, b) = -(1 / m) * sum_{i=1}^{m} [y_i ln(y_hat_i) + (1 - y_i) ln(1 - y_hat_i)]
                  + (lambda / (2m)) * ||w||_2^2
    """
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    if lambda_l2 < 0.0:
        raise ValueError(f"Parameter regularisasi lambda_l2 tidak boleh negatif, diterima: {lambda_l2}.")
    m = len(y_true)
    if m == 0:
        raise ValueError("y_true dan y_pred tidak boleh kosong.")
    eps = 1e-15
    total = 0.0
    for yt, yp in zip(y_true, y_pred):
        p = max(min(float(yp), 1.0 - eps), eps)
        # Kontribusi sampel ke-i: y_i * ln(p_i) + (1 - y_i) * ln(1 - p_i)
        total += yt * math.log(p) + (1.0 - yt) * math.log(1.0 - p)
    loss = -total / m
    if lambda_l2 > 0.0 and weights is not None:
        # Penalti Ridge / L2: (lambda / (2m)) * ||w||_2^2
        loss += (lambda_l2 / (2.0 * m)) * dot(weights, weights)
    return loss


def binary_cross_entropy_gradient(y_true: Sequence[int], y_pred: Sequence[float]) -> List[float]:
    """
    Menghitung turunan parsial Binary Cross-Entropy terhadap setiap probabilitas prediksi y_hat_i.

    RUMUS MATEMATIS:
        dL_i / dy_hat_i = -(y_i / y_hat_i) + ((1 - y_i) / (1 - y_hat_i))
    """
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    if not y_true:
        raise ValueError("y_true dan y_pred tidak boleh kosong.")
    eps = 1e-15
    return [
        -(yt / max(yp, eps)) + ((1.0 - yt) / max(1.0 - yp, eps))
        for yt, yp in zip(y_true, y_pred)
    ]


def mean_squared_error(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    lambda_l2: float = 0.0,
    weights: Optional[Sequence[float]] = None,
) -> float:
    """
    Menghitung Mean Squared Error (MSE) dengan penalti regularisasi L2 opsional.

    RUMUS MATEMATIS:
        J_MSE(w, b) = (1 / m) * sum_{i=1}^{m} (y_hat_i - y_i)^2 + (lambda / (2m)) * ||w||_2^2
    """
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    if lambda_l2 < 0.0:
        raise ValueError(f"Parameter regularisasi lambda_l2 tidak boleh negatif, diterima: {lambda_l2}.")
    m = len(y_true)
    if m == 0:
        raise ValueError("y_true dan y_pred tidak boleh kosong.")
    # Rumus: J_MSE = (1 / m) * sum((y_hat_i - y_i)^2)
    loss = sum((yp - yt) ** 2 for yt, yp in zip(y_true, y_pred)) / m
    if lambda_l2 > 0.0 and weights is not None:
        loss += (lambda_l2 / (2.0 * m)) * dot(weights, weights)
    return loss


def half_mean_squared_error(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    lambda_l2: float = 0.0,
    weights: Optional[Sequence[float]] = None,
) -> float:
    """
    Menghitung Half-MSE yang bersesuaian langsung dengan gradien linear (1/m) * X^T (y_hat - y).

    RUMUS MATEMATIS:
        J_half(w, b) = (1 / (2m)) * sum_{i=1}^{m} (y_hat_i - y_i)^2 + (lambda / (2m)) * ||w||_2^2
    """
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    if lambda_l2 < 0.0:
        raise ValueError(f"Parameter regularisasi lambda_l2 tidak boleh negatif, diterima: {lambda_l2}.")
    m = len(y_true)
    if m == 0:
        raise ValueError("y_true dan y_pred tidak boleh kosong.")
    # Rumus: J_half = (1 / (2m)) * sum((y_hat_i - y_i)^2) + (lambda / (2m)) * ||w||_2^2
    loss = sum((yp - yt) ** 2 for yt, yp in zip(y_true, y_pred)) / (2.0 * m)
    if lambda_l2 > 0.0 and weights is not None:
        loss += (lambda_l2 / (2.0 * m)) * dot(weights, weights)
    return loss


def mean_squared_error_gradient(y_true: Sequence[float], y_pred: Sequence[float]) -> List[float]:
    """
    Menghitung turunan parsial fungsi biaya MSE terhadap setiap prediksi y_hat_i.

    RUMUS MATEMATIS:
        dJ_MSE / dy_hat_i = (2 / m) * (y_hat_i - y_i)
    """
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    m = len(y_true)
    if m == 0:
        raise ValueError("y_true dan y_pred tidak boleh kosong.")
    return [2.0 * (yp - yt) / m for yt, yp in zip(y_true, y_pred)]


# ============================================================================
# 5. PERHITUNGAN GRADIEN ANALITIK (LOGISTIK & LINEAR)
# ============================================================================

def compute_gradient_logistic(
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    y_pred: Sequence[float],
    lambda_l2: float = 0.0,
    W: Optional[Sequence[float]] = None,
) -> Tuple[List[float], float]:
    """
    Menghitung gradien analitik Binary Cross-Entropy (+ L2) untuk regresi logistik.

    RUMUS MATEMATIS:
        nabla_w J = (1 / m) * X^T * (y_hat - y) + (lambda / m) * w
        dJ / db   = (1 / m) * sum_{i=1}^{m} (y_hat_i - y_i)
    """
    _validate_matrix(X, "X")
    _validate_same_length(y, y_pred, "y", "y_pred")
    if len(X) != len(y):
        raise ValueError(f"Jumlah sampel X ({len(X)}) != panjang label y ({len(y)}).")
    if lambda_l2 < 0.0:
        raise ValueError(f"Parameter lambda_l2 tidak boleh negatif, diterima: {lambda_l2}.")

    m = len(y)
    n = len(X[0])
    if lambda_l2 > 0.0 and W is not None and len(W) != n:
        raise ValueError(f"Dimensi bobot W ({len(W)}) != jumlah fitur X ({n}).")

    Xt = transpose(X)
    # Galat residu: e_i = y_hat_i - y_i
    error = subtract(y_pred, y)
    # Rumus gradien bobot: nabla_w J = (1/m) * X^T (y_hat - y)
    dW = [(1.0 / m) * dot(Xt[j], error) for j in range(n)]
    if lambda_l2 > 0.0 and W is not None:
        # Tambahan gradien regularisasi L2: +(lambda / m) * w
        dW = [dw + (lambda_l2 / m) * w for dw, w in zip(dW, W)]
    # Rumus gradien bias: dJ/db = (1/m) * sum(y_hat_i - y_i)
    db = (1.0 / m) * sum(error)
    return dW, db


def compute_gradient_linear(
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    y_pred: Sequence[float],
    lambda_l2: float = 0.0,
    W: Optional[Sequence[float]] = None,
) -> Tuple[List[float], float]:
    """
    Menghitung gradien analitik Half-MSE (+ L2) untuk regresi linear.

    RUMUS MATEMATIS:
        J_half(w, b) = (1 / (2m)) * sum_{i=1}^{m} (y_hat_i - y_i)^2 + (lambda / (2m)) * ||w||_2^2
        nabla_w J    = (1 / m) * X^T * (y_hat - y) + (lambda / m) * w
        dJ / db      = (1 / m) * sum_{i=1}^{m} (y_hat_i - y_i)
    """
    _validate_matrix(X, "X")
    _validate_same_length(y, y_pred, "y", "y_pred")
    if len(X) != len(y):
        raise ValueError(f"Jumlah sampel X ({len(X)}) != panjang target y ({len(y)}).")
    if lambda_l2 < 0.0:
        raise ValueError(f"Parameter lambda_l2 tidak boleh negatif, diterima: {lambda_l2}.")

    m = len(y)
    n = len(X[0])
    if lambda_l2 > 0.0 and W is not None and len(W) != n:
        raise ValueError(f"Dimensi bobot W ({len(W)}) != jumlah fitur X ({n}).")

    Xt = transpose(X)
    # Galat residu: e_i = y_hat_i - y_i
    error = subtract(y_pred, y)
    # Rumus gradien bobot: nabla_w J = (1/m) * X^T (y_hat - y)
    dW = [(1.0 / m) * dot(Xt[j], error) for j in range(n)]
    if lambda_l2 > 0.0 and W is not None:
        # Tambahan gradien regularisasi L2: +(lambda / m) * w
        dW = [dw + (lambda_l2 / m) * w for dw, w in zip(dW, W)]
    # Rumus gradien bias: dJ/db = (1/m) * sum(y_hat_i - y_i)
    db = (1.0 / m) * sum(error)
    return dW, db


# ============================================================================
# 6. ATURAN PEMBARUAN OPTIMIZER (BATCH GD, SGD, MOMENTUM, ADAM)
# ============================================================================

def gradient_descent_step(
    W: Sequence[float],
    b: float,
    dW: Sequence[float],
    db: float,
    learning_rate: float,
) -> Tuple[List[float], float]:
    """
    Melakukan satu langkah pembaruan parameter Batch Gradient Descent standar.

    RUMUS MATEMATIS:
        w_{t+1} = w_t - alpha * nabla_w J
        b_{t+1} = b_t - alpha * (dJ / db)
    """
    _validate_same_length(W, dW, "W", "dW")
    _validate_positive(learning_rate, "learning_rate")
    # Rumus: theta_{t+1} = theta_t - alpha * g_t
    W_new = subtract(W, multiply_scalar(learning_rate, dW))
    b_new = float(b - learning_rate * db)
    return W_new, b_new


def sgd_step(
    W: Sequence[float],
    b: float,
    dW: Sequence[float],
    db: float,
    learning_rate: float,
) -> Tuple[List[float], float]:
    """
    Melakukan satu langkah pembaruan Stochastic Gradient Descent (SGD) dari gradien sampel/mini-batch.

    RUMUS MATEMATIS:
        w_{t+1} = w_t - alpha * g_tilde_w
        b_{t+1} = b_t - alpha * g_tilde_b
    """
    return gradient_descent_step(W, b, dW, db, learning_rate)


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
    """
    Melakukan satu langkah pembaruan Gradient Descent dengan Momentum (EMA kecepatan).

    RUMUS MATEMATIS:
        v_t     = beta * v_{t-1} + (1 - beta) * g_t
        w_{t+1} = w_t - alpha * v_W,t
        b_{t+1} = b_t - alpha * v_b,t
    """
    _validate_same_length(W, dW, "W", "dW")
    _validate_same_length(W, v_W, "W", "v_W")
    _validate_positive(learning_rate, "learning_rate")
    if not (0.0 <= beta < 1.0):
        raise ValueError(f"Koefisien momentum beta harus berada di [0, 1), diterima: {beta}.")

    # Rumus kecepatan: v_t = beta * v_{t-1} + (1 - beta) * g_t
    v_W_new = add(multiply_scalar(beta, v_W), multiply_scalar(1.0 - beta, dW))
    v_b_new = float(beta * v_b + (1.0 - beta) * db)
    # Rumus pembaruan: theta_{t+1} = theta_t - alpha * v_t
    W_new = subtract(W, multiply_scalar(learning_rate, v_W_new))
    b_new = float(b - learning_rate * v_b_new)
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
    learning_rate: float = 0.001,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> Tuple[List[float], float, List[float], float, List[float], float]:
    """
    Melakukan satu langkah pembaruan Adam (Adaptive Moment Estimation) dengan koreksi bias.

    RUMUS MATEMATIS:
        m_t     = beta1 * m_{t-1} + (1 - beta1) * g_t
        v_t     = beta2 * v_{t-1} + (1 - beta2) * (g_t (o) g_t)
        m_hat_t = m_t / (1 - beta1^t)
        v_hat_t = v_t / (1 - beta2^t)
        theta_{t+1} = theta_t - alpha * m_hat_t / (sqrt(v_hat_t) + eps)
    """
    _validate_same_length(W, dW, "W", "dW")
    _validate_same_length(W, m_W, "W", "m_W")
    _validate_same_length(W, v_W, "W", "v_W")
    _validate_positive(learning_rate, "learning_rate")
    _validate_positive(eps, "eps")
    if t < 1:
        raise ValueError(f"Langkah waktu Adam t harus >= 1, diterima: {t}.")
    if not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0):
        raise ValueError(f"beta1 ({beta1}) dan beta2 ({beta2}) harus berada di [0, 1).")

    # Momen pertama (mean) dan momen kedua (uncentered variance)
    m_W_new = [beta1 * mw + (1.0 - beta1) * dw for mw, dw in zip(m_W, dW)]
    m_b_new = float(beta1 * m_b + (1.0 - beta1) * db)
    v_W_new = [beta2 * vw + (1.0 - beta2) * (dw * dw) for vw, dw in zip(v_W, dW)]
    v_b_new = float(beta2 * v_b + (1.0 - beta2) * (db * db))

    # Koreksi bias awal: 1 - beta^t
    b1_corr = 1.0 - (beta1 ** t)
    b2_corr = 1.0 - (beta2 ** t)
    W_new = [
        w - learning_rate * (mw / b1_corr) / (math.sqrt(vw / b2_corr) + eps)
        for w, mw, vw in zip(W, m_W_new, v_W_new)
    ]
    b_new = float(b - learning_rate * (m_b_new / b1_corr) / (math.sqrt(v_b_new / b2_corr) + eps))
    return W_new, b_new, m_W_new, m_b_new, v_W_new, v_b_new


# ============================================================================
# 7. OPTIMISASI FUNGSI MATEMATIS UMUM (1D & N-DIMENSI)
# ============================================================================

def numerical_gradient_1d(f: Callable[[float], float], x: float, h: float = 1e-6) -> float:
    """
    Menaksir turunan pertama fungsi skalar f(x) menggunakan beda hingga pusat orde-2.

    RUMUS MATEMATIS:
        f'(x) ≈ (f(x + h) - f(x - h)) / (2h)   [galat pemotongan O(h^2)]
    """
    _validate_positive(h, "h")
    # Rumus beda hingga pusat: (f(x + h) - f(x - h)) / (2h)
    return float((f(x + h) - f(x - h)) / (2.0 * h))


def numerical_gradient(
    f: Callable[[List[float]], float],
    x: Sequence[float],
    h: float = 1e-6,
) -> List[float]:
    """
    Menaksir vektor gradien fungsi multivariat f(x) dengan beda hingga pusat di setiap koordinat.

    RUMUS MATEMATIS:
        (nabla f(x))_j ≈ (f(x + h * e_j) - f(x - h * e_j)) / (2h)
    """
    _validate_positive(h, "h")
    if not x:
        raise ValueError("Vektor titik evaluasi x tidak boleh kosong.")
    x_list = [float(v) for v in x]
    grad: List[float] = []
    for j in range(len(x_list)):
        x_plus = x_list.copy()
        x_minus = x_list.copy()
        x_plus[j] += h
        x_minus[j] -= h
        # Turunan parsial ke-j dengan beda hingga pusat
        grad.append((f(x_plus) - f(x_minus)) / (2.0 * h))
    return grad


def minimize_1d(
    f: Callable[[float], float],
    x0: float,
    grad_f: Optional[Callable[[float], float]] = None,
    learning_rate: float = 0.1,
    n_iterations: int = 100,
    tol: float = 1e-9,
    max_abs_x: float = 1e12,
) -> Dict[str, object]:
    """
    Meminimalkan fungsi skalar terdiferensialkan f(x) memakai Gradient Descent 1D.

    Jika grad_f tidak disediakan, turunan f'(x) dihitung secara numerik memakai
    metode beda hingga pusat.

    RUMUS MATEMATIS:
        x_{t+1} = x_t - alpha * f'(x_t)
        Syarat konvergensi pada fungsi L-smooth konveks: 0 < alpha < 2 / L
    """
    _validate_positive(learning_rate, "learning_rate")
    if n_iterations < 1:
        raise ValueError(f"n_iterations harus >= 1, diterima: {n_iterations}.")
    if tol < 0.0:
        raise ValueError(f"Toleransi tol tidak boleh negatif, diterima: {tol}.")

    x = float(x0)
    x_history: List[float] = [x]
    f_history: List[float] = [float(f(x))]
    grad_history: List[float] = []
    converged = False
    diverged = False

    for _ in range(n_iterations):
        g = float(grad_f(x)) if grad_f is not None else numerical_gradient_1d(f, x)
        grad_history.append(g)

        if abs(g) <= tol:
            converged = True
            break

        # Rumus iterasi Gradient Descent 1D: x_{t+1} = x_t - alpha * f'(x_t)
        x_next = x - learning_rate * g
        if not math.isfinite(x_next) or abs(x_next) > max_abs_x:
            diverged = True
            break

        x = x_next
        x_history.append(x)
        f_history.append(float(f(x)))

    return {
        "x_opt": x,
        "f_opt": f_history[-1],
        "x_history": x_history,
        "f_history": f_history,
        "grad_history": grad_history,
        "converged": converged,
        "diverged": diverged,
        "iterations": len(x_history) - 1,
    }


def minimize_nd(
    f: Callable[[List[float]], float],
    x0: Sequence[float],
    grad_f: Optional[Callable[[List[float]], List[float]]] = None,
    learning_rate: float = 0.05,
    n_iterations: int = 200,
    optimizer: str = "gd",
    beta: float = 0.9,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    tol: float = 1e-9,
    max_norm: float = 1e12,
) -> Dict[str, object]:
    """
    Meminimalkan fungsi multivariat f(x), x in R^d, dengan pilihan optimizer GD, Momentum, atau Adam.

    Jika grad_f bernilai None, gradien dihitung otomatis dengan beda hingga pusat.

    RUMUS MATEMATIS:
        GD       : x_{t+1} = x_t - alpha * nabla f(x_t)
        Momentum : v_t = beta * v_{t-1} + (1 - beta) * nabla f(x_t)
                   x_{t+1} = x_t - alpha * v_t
        Adam     : m_t, v_t -> koreksi bias m_hat_t, v_hat_t
                   x_{t+1} = x_t - alpha * m_hat_t / (sqrt(v_hat_t) + eps)
    """
    if not x0:
        raise ValueError("Titik awal x0 tidak boleh kosong.")
    _validate_positive(learning_rate, "learning_rate")
    if n_iterations < 1:
        raise ValueError(f"n_iterations harus >= 1, diterima: {n_iterations}.")
    if tol < 0.0:
        raise ValueError(f"Toleransi tol tidak boleh negatif, diterima: {tol}.")
    opt_key = optimizer.lower()
    if opt_key not in ("gd", "momentum", "adam"):
        raise ValueError(f"Optimizer tidak dikenal: '{optimizer}'. Pilih 'gd', 'momentum', atau 'adam'.")

    x = [float(v) for v in x0]
    dim = len(x)
    v_state = [0.0] * dim
    m_state = [0.0] * dim

    x_history: List[List[float]] = [x.copy()]
    f_history: List[float] = [float(f(x))]
    grad_norm_history: List[float] = []
    converged = False
    diverged = False

    for step in range(1, n_iterations + 1):
        g = [float(v) for v in grad_f(x)] if grad_f is not None else numerical_gradient(f, x)
        if len(g) != dim:
            raise ValueError(f"Dimensi gradien ({len(g)}) != dimensi x ({dim}).")

        g_norm = magnitude(g)
        grad_norm_history.append(g_norm)
        if g_norm <= tol:
            converged = True
            break

        if opt_key == "gd":
            x_next, _ = gradient_descent_step(x, 0.0, g, 0.0, learning_rate)
        elif opt_key == "momentum":
            x_next, _, v_state, _ = momentum_step(x, 0.0, g, 0.0, v_state, 0.0, learning_rate, beta=beta)
        else:
            x_next, _, m_state, _, v_state, _ = adam_step(
                x, 0.0, g, 0.0, m_state, 0.0, v_state, 0.0,
                t=step, learning_rate=learning_rate, beta1=beta1, beta2=beta2, eps=eps,
            )

        if any(not math.isfinite(val) for val in x_next) or magnitude(x_next) > max_norm:
            diverged = True
            break

        x = x_next
        x_history.append(x.copy())
        f_history.append(float(f(x)))

    return {
        "x_opt": x,
        "f_opt": f_history[-1],
        "x_history": x_history,
        "f_history": f_history,
        "grad_norm_history": grad_norm_history,
        "converged": converged,
        "diverged": diverged,
        "iterations": len(x_history) - 1,
    }


# ============================================================================
# 8. METRIK EVALUASI KLASIFIKASI BINER
# ============================================================================

def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int]) -> Tuple[int, int, int, int]:
    """
    Menghitung komponen confusion matrix biner: (TP, TN, FP, FN).

    RUMUS MATEMATIS:
        TP = jumlah (y=1, y_hat=1), TN = jumlah (y=0, y_hat=0)
        FP = jumlah (y=0, y_hat=1), FN = jumlah (y=1, y_hat=0)
    """
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    tp = tn = fp = fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 0:
            tn += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 1 and yp == 0:
            fn += 1
        else:
            raise ValueError(f"Label biner harus 0 atau 1, ditemukan pasangan ({yt}, {yp}).")
    return tp, tn, fp, fn


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """
    Menghitung proporsi prediksi benar terhadap seluruh sampel.

    RUMUS MATEMATIS:
        Accuracy = (TP + TN) / (TP + TN + FP + FN)
    """
    _validate_same_length(y_true, y_pred, "y_true", "y_pred")
    m = len(y_true)
    if m == 0:
        raise ValueError("y_true dan y_pred tidak boleh kosong.")
    tp, tn, _, _ = confusion_matrix(y_true, y_pred)
    return (tp + tn) / m


def precision(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """
    Menghitung ketepatan prediksi kelas positif (Positive Predictive Value).

    RUMUS MATEMATIS:
        Precision = TP / (TP + FP)
    """
    tp, _, fp, _ = confusion_matrix(y_true, y_pred)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """
    Menghitung sensitivitas deteksi kelas positif (True Positive Rate).

    RUMUS MATEMATIS:
        Recall = TP / (TP + FN)
    """
    tp, _, _, fn = confusion_matrix(y_true, y_pred)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def f1_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """
    Menghitung rata-rata harmonik antara Precision dan Recall.

    RUMUS MATEMATIS:
        F1 = 2 * (Precision * Recall) / (Precision + Recall)
    """
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return (2.0 * p * r) / (p + r) if (p + r) > 0.0 else 0.0


def roc_auc(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """
    Menghitung luas di bawah kurva ROC (ROC AUC) menggunakan peringkat Mann-Whitney U
    dengan penanganan rata-rata peringkat untuk probabilitas bernilai kembar (ties).

    RUMUS MATEMATIS:
        AUC = (sum_{i: y_i=1} rank(p_i) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    """
    _validate_same_length(y_true, y_prob, "y_true", "y_prob")
    if not y_true:
        raise ValueError("y_true dan y_prob tidak boleh kosong.")
    n_pos = sum(1 for yt in y_true if yt == 1)
    n_neg = sum(1 for yt in y_true if yt == 0)
    if n_pos + n_neg != len(y_true):
        raise ValueError("Seluruh elemen y_true harus bernilai biner 0 atau 1.")
    if n_pos == 0 or n_neg == 0:
        return 0.5

    paired = sorted(zip(y_prob, y_true), key=lambda item: item[0])
    pos_ranks = 0.0
    i = 0
    total = len(paired)
    while i < total:
        j = i
        while j + 1 < total and paired[j + 1][0] == paired[i][0]:
            j += 1
        # Peringkat rata-rata (1-based) untuk nilai probabilitas yang identik
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            if paired[k][1] == 1:
                pos_ranks += avg_rank
        i = j + 1

    # Rumus Mann-Whitney U untuk ROC AUC
    return (pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
