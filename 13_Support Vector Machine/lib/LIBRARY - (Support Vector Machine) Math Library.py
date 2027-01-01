import numpy as np


class ManualStandardScaler:
    def __init__(self, eps: float = 1e-12):
        self.mean_ = None
        self.std_ = None
        self.eps = eps

    def fit(self, X: np.ndarray) -> "ManualStandardScaler":
        X_arr = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X_arr, axis=0)
        self.std_ = np.std(X_arr, axis=0, ddof=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler belum di-fit.")
        safe_std = np.where(self.std_ < self.eps, self.eps, self.std_)
        return (np.asarray(X, dtype=float) - self.mean_) / safe_std

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def rbf_kernel_matrix(X1: np.ndarray, X2: np.ndarray, gamma: float) -> np.ndarray:
    X1_arr, X2_arr = np.asarray(X1, dtype=float), np.asarray(X2, dtype=float)
    sq1 = np.sum(X1_arr ** 2, axis=1, keepdims=True)
    sq2 = np.sum(X2_arr ** 2, axis=1, keepdims=True).T
    return np.exp(-gamma * np.maximum(sq1 + sq2 - 2.0 * (X1_arr @ X2_arr.T), 0.0))


def linear_kernel_matrix(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    return np.asarray(X1, dtype=float) @ np.asarray(X2, dtype=float).T


class ManualScratchKernelSVM:
    def __init__(self, C: float = 1.0, gamma: float = 0.3, kernel: str = "rbf", lr: float = 0.05, epochs: int = 300, seed: int = 42):
        self.C = float(C)
        self.gamma = float(gamma)
        self.kernel = kernel
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.X_train_ = None
        self.alpha_ = None
        self.b_ = 0.0
        self.history_loss_ = []

    def _compute_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        return rbf_kernel_matrix(X1, X2, self.gamma) if self.kernel == "rbf" else linear_kernel_matrix(X1, X2)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ManualScratchKernelSVM":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.where(np.asarray(y, dtype=float) > 0, 1.0, -1.0)
        n = X_arr.shape[0]
        rng = np.random.default_rng(self.seed)

        self.X_train_ = X_arr.copy()
        self.alpha_ = rng.normal(0.0, 0.01, size=n)
        self.b_ = 0.0
        self.history_loss_ = []

        K = self._compute_kernel(X_arr, X_arr)
        reg_lambda = 1.0 / (max(self.C, 1e-6) * n)

        for _ in range(self.epochs):
            scores = K @ self.alpha_ + self.b_
            margins = y_arr * scores
            hinge = np.maximum(0.0, 1.0 - margins)
            loss = float(np.mean(hinge)) + 0.5 * reg_lambda * float(self.alpha_.T @ K @ self.alpha_)
            self.history_loss_.append(loss)

            violated = (margins < 1.0).astype(float)
            grad_alpha = -(K.T @ (violated * y_arr)) / n + reg_lambda * (K @ self.alpha_)
            grad_b = -float(np.mean(violated * y_arr))
            self.alpha_ -= self.lr * grad_alpha
            self.b_ -= self.lr * grad_b
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_ is None or self.alpha_ is None:
            raise RuntimeError("Model belum di-fit.")
        return self._compute_kernel(np.asarray(X, dtype=float), self.X_train_) @ self.alpha_ + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0.0, 1, -1)


def hitung_metrik_klasifikasi(y_true: np.ndarray, y_pred: np.ndarray, target_class: int = -1) -> dict[str, float]:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((yt == target_class) & (yp == target_class)))
    tn = int(np.sum((yt != target_class) & (yp != target_class)))
    fp = int(np.sum((yt != target_class) & (yp == target_class)))
    fn = int(np.sum((yt == target_class) & (yp != target_class)))
    acc = (tp + tn) / len(yt) if len(yt) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
