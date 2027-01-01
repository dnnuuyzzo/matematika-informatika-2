"""Library perhitungan Backpropagation Neural Network dan metrik evaluasi."""

import numpy as np


class MinMaxScalerManual:
    def __init__(self, feature_range=(0.0, 1.0)):
        self.feature_range = feature_range
        self.min_val = None
        self.max_val = None

    def fit_transform(self, data):
        arr = np.asarray(data, dtype=float)
        self.min_val = np.min(arr, axis=0)
        self.max_val = np.max(arr, axis=0)
        return self.transform(arr)

    def transform(self, data):
        arr = np.asarray(data, dtype=float)
        rng = np.where((self.max_val - self.min_val) == 0, 1.0, self.max_val - self.min_val)
        norm = (arr - self.min_val) / rng
        lo, hi = self.feature_range
        return norm * (hi - lo) + lo

    def inverse_transform(self, data_norm):
        arr = np.asarray(data_norm, dtype=float)
        lo, hi = self.feature_range
        norm = (arr - lo) / (hi - lo + 1e-12)
        return norm * (self.max_val - self.min_val) + self.min_val


def relu(z):
    return np.maximum(0.0, z)


def relu_derivative(z):
    return (np.asarray(z, dtype=float) > 0).astype(float)


def sigmoid(z):
    zc = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-zc))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def hitung_rmse(y_true, y_pred):
    yt, yp = np.asarray(y_true, dtype=float).ravel(), np.asarray(y_pred, dtype=float).ravel()
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def hitung_mae(y_true, y_pred):
    yt, yp = np.asarray(y_true, dtype=float).ravel(), np.asarray(y_pred, dtype=float).ravel()
    return float(np.mean(np.abs(yt - yp)))


def hitung_mape(y_true, y_pred):
    yt, yp = np.asarray(y_true, dtype=float).ravel(), np.asarray(y_pred, dtype=float).ravel()
    return float(np.mean(np.abs((yt - yp) / (np.abs(yt) + 1e-12))) * 100.0)


def hitung_directional_accuracy(y_true, y_pred):
    yt, yp = np.asarray(y_true, dtype=float).ravel(), np.asarray(y_pred, dtype=float).ravel()
    if len(yt) < 2:
        return 0.0
    return float(np.mean(np.sign(np.diff(yt)) == np.sign(np.diff(yp))) * 100.0)


class SimpleBPNN:
    """Backpropagation Neural Network 1 hidden layer (ReLU -> Linear)."""

    def __init__(self, n_input, n_hidden, learning_rate=0.05, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_input), size=(n_input, n_hidden))
        self.b1 = np.zeros((1, n_hidden))
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros((1, 1))
        self.lr = learning_rate
        self.loss_history = []

    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = relu(self.Z1)
        self.y_hat = self.A1 @ self.W2 + self.b2
        return self.y_hat

    def backward(self, X, y):
        m = X.shape[0]
        dz2 = (self.y_hat - y) / m
        dw2 = self.A1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * relu_derivative(self.Z1)
        dw1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        self.W2 -= self.lr * dw2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dw1
        self.b1 -= self.lr * db1

    def fit(self, X, y, epochs=300):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1, 1)
        self.loss_history = []
        for _ in range(epochs):
            pred = self.forward(X_arr)
            loss = float(np.mean((pred - y_arr) ** 2))
            self.loss_history.append(loss)
            self.backward(X_arr, y_arr)
        return self

    def predict(self, X):
        return self.forward(np.asarray(X, dtype=float))
