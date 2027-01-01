from typing import Callable, List, Optional, Tuple
import numpy as np
import pandas as pd


class LineSearch:
    @staticmethod
    def backtracking(
        f: Callable[[np.ndarray], float],
        grad_f: Callable[[np.ndarray], np.ndarray],
        w: np.ndarray,
        d: np.ndarray,
        alpha_init: float = 1.0,
        rho: float = 0.5,
        c: float = 1e-4,
    ) -> float:
        alpha = alpha_init
        f_w = f(w)
        directional = float(np.dot(grad_f(w), d))
        if directional >= 0.0:
            return 0.0
        while f(w + alpha * d) > f_w + c * alpha * directional:
            alpha *= rho
            if alpha < 1e-10:
                break
        return alpha


class ConjugateGradientOptimizer:
    @staticmethod
    def minimize(
        f: Callable[[np.ndarray], float],
        grad_f: Callable[[np.ndarray], np.ndarray],
        w_start: np.ndarray,
        method: str = "polak_ribiere",
        epochs: int = 300,
        restart_interval: int = 20,
        tol: float = 1e-9,
    ) -> Tuple[np.ndarray, List[float]]:
        theta = w_start.astype(float).copy()
        g = grad_f(theta)
        direction = -g.copy()
        history = [float(f(theta))]

        for epoch in range(epochs):
            if np.linalg.norm(g) < tol:
                break

            alpha = LineSearch.backtracking(f, grad_f, theta, direction)
            if alpha == 0.0:
                direction = -g
                alpha = LineSearch.backtracking(f, grad_f, theta, direction, alpha_init=0.5)
                if alpha == 0.0:
                    break

            theta_new = theta + alpha * direction
            g_new = grad_f(theta_new)

            if (epoch + 1) % max(restart_interval, 1) == 0:
                beta = 0.0
            elif method == "polak_ribiere":
                denom = float(np.dot(g, g)) + 1e-12
                beta = max(0.0, float(np.dot(g_new, g_new - g)) / denom)
            elif method == "fletcher_reeves":
                denom = float(np.dot(g, g)) + 1e-12
                beta = float(np.dot(g_new, g_new)) / denom
            else:
                beta = 0.0

            direction_new = -g_new + beta * direction
            if float(np.dot(g_new, direction_new)) >= 0.0:
                direction_new = -g_new.copy()

            theta, g, direction = theta_new, g_new, direction_new
            history.append(float(f(theta)))
        return theta, history


def linear_conjugate_gradient(
    A: np.ndarray,
    b: np.ndarray,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_iter: Optional[int] = None,
) -> Tuple[np.ndarray, List[float]]:
    """Menyelesaikan sistem persamaan linear SPD Ax = b dengan metode Conjugate Gradient."""
    n = len(b)
    x = np.zeros(n, dtype=float) if x0 is None else x0.astype(float).copy()
    r = b - A @ x
    p = r.copy()
    rs_old = float(np.dot(r, r))
    residuals = [float(np.sqrt(rs_old))]
    iters = n * 2 if max_iter is None else max_iter

    for _ in range(iters):
        if np.sqrt(rs_old) < tol:
            break
        Ap = A @ p
        denom = float(np.dot(p, Ap))
        if abs(denom) < 1e-15:
            break
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = float(np.dot(r, r))
        residuals.append(float(np.sqrt(rs_new)))
        if np.sqrt(rs_new) < tol:
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x, residuals


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def min_max_normalize(arr: np.ndarray, d_min: float, d_max: float) -> np.ndarray:
    return 0.1 + 0.8 * (arr - d_min) / (d_max - d_min)


def min_max_denormalize(arr_norm: np.ndarray, d_min: float, d_max: float) -> np.ndarray:
    return d_min + (arr_norm - 0.1) * (d_max - d_min) / 0.8


def load_ahh_dataset() -> pd.DataFrame:
    data = [
        ("Nias", 69.18, 69.43, 69.68, 69.75, 69.78, 70.06),
        ("Mandailing Natal", 61.97, 62.24, 62.51, 62.60, 63.05, 62.65),
        ("Tapanuli Selatan", 64.28, 64.55, 64.82, 64.91, 65.28, 64.97),
        ("Tapanuli Tengah", 66.66, 66.82, 67.08, 67.15, 67.24, 67.58),
        ("Tapanuli Utara", 67.86, 68.11, 68.46, 68.63, 68.76, 69.16),
        ("Toba", 69.36, 69.59, 69.93, 70.08, 70.76, 70.29),
        ("Labuhan Batu", 69.44, 69.60, 69.86, 69.93, 70.37, 69.95),
        ("Asahan", 67.57, 67.79, 68.11, 68.26, 68.37, 68.73),
        ("Simalungun", 70.53, 70.75, 71.07, 71.22, 71.78, 71.37),
        ("Dairi", 68.13, 68.41, 68.79, 69.00, 69.19, 69.64),
        ("Karo", 70.77, 70.97, 71.27, 71.40, 72.03, 71.58),
        ("Deli Serdang", 71.11, 71.31, 71.61, 71.73, 71.77, 72.07),
        ("Langkat", 67.94, 68.22, 68.59, 68.80, 68.97, 69.39),
        ("Nias Selatan", 68.00, 68.24, 68.58, 68.74, 68.86, 69.21),
        ("Humbang Hasundutan", 68.41, 68.69, 69.06, 69.27, 69.51, 70.02),
        ("Pakpak Bharat", 65.05, 65.27, 65.59, 65.74, 65.96, 66.44),
        ("Samosir", 70.68, 70.87, 71.16, 71.27, 71.41, 71.82),
        ("Serdang Bedagai", 67.79, 68.08, 68.46, 68.68, 68.82, 69.21),
        ("Batu Bara", 66.10, 66.38, 66.75, 66.96, 67.13, 67.55),
        ("Padang Lawas Utara", 66.58, 66.77, 67.06, 67.17, 67.22, 67.53),
        ("Padang Lawas", 66.50, 66.69, 66.98, 67.09, 67.13, 67.43),
        ("Labuhanbatu Selatan", 68.14, 68.39, 68.64, 68.71, 68.81, 69.16),
        ("Labuanbatu Utara", 68.91, 69.09, 69.37, 69.46, 69.56, 69.91),
        ("Nias Utara", 68.77, 68.98, 69.29, 69.43, 69.55, 69.90),
        ("Nias Barat", 68.28, 68.50, 68.82, 68.96, 69.08, 69.43),
        ("Sibolga", 68.05, 68.36, 68.77, 69.01, 69.25, 69.77),
        ("Tanjungbalai", 62.28, 62.60, 63.02, 63.27, 63.44, 63.87),
        ("Pematangsiantar", 72.63, 72.93, 73.33, 73.55, 73.77, 74.25),
        ("Tebing Tinggi", 70.28, 70.47, 70.76, 70.87, 70.95, 71.29),
        ("Medan", 72.40, 72.64, 72.98, 73.14, 73.23, 73.58),
        ("Binjai", 71.75, 71.95, 72.25, 72.38, 72.45, 72.79),
        ("Padangsidimpuan", 68.41, 68.73, 69.15, 69.41, 69.50, 69.84),
        ("Gunungsitoli", 70.42, 70.67, 71.02, 71.19, 71.32, 71.71),
    ]
    return pd.DataFrame(data, columns=["Kabupaten/Kota", "2017", "2018", "2019", "2020", "2021", "2022"])


class NeuralNetworkCG:
    def __init__(self, input_size: int, hidden_size: int, output_size: int = 1, seed: int = 42, weight_decay: float = 0.0):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.weight_decay = weight_decay
        rng = np.random.RandomState(seed)
        W1 = rng.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        b1 = np.zeros(hidden_size)
        W2 = rng.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        b2 = np.zeros(output_size)
        self.theta = np.concatenate([W1.ravel(), b1.ravel(), W2.ravel(), b2.ravel()])

    def _unpack(self, theta: np.ndarray):
        s1 = self.input_size * self.hidden_size
        W1 = theta[:s1].reshape(self.input_size, self.hidden_size)
        b1 = theta[s1 : s1 + self.hidden_size]
        s2 = self.hidden_size * self.output_size
        off = s1 + self.hidden_size
        W2 = theta[off : off + s2].reshape(self.hidden_size, self.output_size)
        b2 = theta[off + s2 :]
        return W1, b1, W2, b2

    def forward(self, X: np.ndarray, theta: Optional[np.ndarray] = None):
        W1, b1, W2, b2 = self._unpack(self.theta if theta is None else theta)
        a1 = sigmoid(X @ W1 + b1)
        a2 = sigmoid(a1 @ W2 + b2)
        return a1, a2

    def loss_and_grad(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray):
        W1, b1, W2, b2 = self._unpack(theta)
        n = X.shape[0]
        a1, y_pred = self.forward(X, theta)
        err = y_pred - y
        loss = float(np.mean(err ** 2)) + 0.5 * self.weight_decay * float(np.sum(theta ** 2))

        d_loss = (2.0 / n) * err
        delta2 = d_loss * (y_pred * (1.0 - y_pred))
        dW2 = a1.T @ delta2 + self.weight_decay * W2
        db2 = np.sum(delta2, axis=0) + self.weight_decay * b2
        delta1 = (delta2 @ W2.T) * (a1 * (1.0 - a1))
        dW1 = X.T @ delta1 + self.weight_decay * W1
        db1 = np.sum(delta1, axis=0) + self.weight_decay * b1
        return loss, np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])

    def fit(self, X: np.ndarray, y: np.ndarray, method: str = "polak_ribiere", epochs: int = 300, restart_interval: int = 20) -> List[float]:
        f_fn = lambda t: self.loss_and_grad(X, y, t)[0]
        g_fn = lambda t: self.loss_and_grad(X, y, t)[1]
        self.theta, history = ConjugateGradientOptimizer.minimize(
            f_fn, g_fn, self.theta, method=method, epochs=epochs, restart_interval=restart_interval
        )
        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[1]
