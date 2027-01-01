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


def _fit_scaler(train: np.ndarray):
    mean = train.mean(axis=0, keepdims=True)
    std = np.where(train.std(axis=0, keepdims=True) < 1e-12, 1.0, train.std(axis=0, keepdims=True))
    return lambda x: (x - mean) / std


def build_dataset():
    raw = cg_lib.load_ahh_dataset().iloc[:, 1:].values.astype(float)
    x_tr, y_tr = raw[:, 0:4], raw[:, 4:5]
    x_te, y_te = raw[:, 1:5], raw[:, 5:6]
    x_tr = np.hstack([x_tr, np.diff(x_tr, axis=1), x_tr.mean(axis=1, keepdims=True)])
    x_te = np.hstack([x_te, np.diff(x_te, axis=1), x_te.mean(axis=1, keepdims=True)])
    scale_x = _fit_scaler(x_tr)
    ym, ys = float(y_tr.mean()), float(max(y_tr.std(), 1e-12))
    inv_y = lambda y: y * ys + ym
    return scale_x(x_tr), (y_tr - ym) / ys, scale_x(x_te), (y_te - ym) / ys, inv_y


class TanhMLP:
    def __init__(self, in_dim: int, hidden_dim: int, seed: int = 42, weight_decay: float = 1e-3):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / in_dim) * 0.25, size=(in_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.normal(0.0, 0.1, size=(hidden_dim, 1))
        self.b2 = np.zeros((1, 1))
        self.weight_decay = weight_decay

    def _pack(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()])

    def _unpack(self, theta: np.ndarray) -> None:
        n1, nb1, n2 = self.W1.size, self.b1.size, self.W2.size
        self.W1 = theta[:n1].reshape(self.W1.shape)
        self.b1 = theta[n1 : n1 + nb1].reshape(self.b1.shape)
        self.W2 = theta[n1 + nb1 : n1 + nb1 + n2].reshape(self.W2.shape)
        self.b2 = theta[n1 + nb1 + n2 :].reshape(self.b2.shape)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.tanh(X @ self.W1 + self.b1) @ self.W2 + self.b2

    def loss_and_grad(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray):
        self._unpack(theta)
        n = X.shape[0]
        h = np.tanh(X @ self.W1 + self.b1)
        err = (h @ self.W2 + self.b2) - y
        loss = float(np.mean(err ** 2)) + 0.5 * self.weight_decay * float(np.sum(theta ** 2))
        d_pred = (2.0 / n) * err
        g_W2 = h.T @ d_pred + self.weight_decay * self.W2
        g_b2 = np.sum(d_pred, axis=0, keepdims=True) + self.weight_decay * self.b2
        d_h = (d_pred @ self.W2.T) * (1.0 - h ** 2)
        g_W1 = X.T @ d_h + self.weight_decay * self.W1
        g_b1 = np.sum(d_h, axis=0, keepdims=True) + self.weight_decay * self.b1
        return loss, np.concatenate([g_W1.ravel(), g_b1.ravel(), g_W2.ravel(), g_b2.ravel()])

    def fit(self, X: np.ndarray, y: np.ndarray, method: str = "polak_ribiere", epochs: int = 250, restart_interval: int = 20):
        theta = self._pack()
        if method == "adam":
            hist, m, v = [], np.zeros_like(theta), np.zeros_like(theta)
            for t in range(1, epochs + 1):
                loss, grad = self.loss_and_grad(X, y, theta)
                hist.append(loss)
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * (grad ** 2)
                theta = theta - 0.01 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            self._unpack(theta)
            return hist

        theta, hist = cg_lib.ConjugateGradientOptimizer.minimize(
            lambda t: self.loss_and_grad(X, y, t)[0],
            lambda t: self.loss_and_grad(X, y, t)[1],
            theta, method=method, epochs=epochs, restart_interval=restart_interval,
        )
        self._unpack(theta)
        return hist


def main() -> None:
    print("EKSPERIMEN PERBANDINGAN OPTIMIZER DAN ABLASI HYPERPARAMETER")
    X_tr, y_tr, X_te, y_te, inv_y = build_dataset()

    fig1, ax1 = plt.subplots(figsize=(8, 4.8))
    for method in ["polak_ribiere", "fletcher_reeves", "adam"]:
        hist = TanhMLP(X_tr.shape[1], 10).fit(X_tr, y_tr, method=method, epochs=250)
        print(f"  Optimizer {method:<16} | Final Loss={hist[-1]:.8f}")
        ax1.plot(hist, linewidth=2, label=method)
    ax1.set_yscale("log")
    ax1.set_title("Perbandingan Konvergensi Optimizer (CG-PR vs CG-FR vs Adam)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (Skala Log)")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Conjugate Gradient Method) Perbandingan Konvergensi Optimizer.png", dpi=150)
    plt.close(fig1)

    hidden_dims = [4, 10, 24, 55]
    restarts = [5, 20, 9999]
    rmse_mat = np.zeros((len(hidden_dims), len(restarts)))
    for i, h in enumerate(hidden_dims):
        for j, r in enumerate(restarts):
            model = TanhMLP(X_tr.shape[1], h)
            model.fit(X_tr, y_tr, method="polak_ribiere", epochs=250, restart_interval=r)
            rmse_mat[i, j] = float(np.sqrt(np.mean((inv_y(y_te) - inv_y(model.predict(X_te))) ** 2)))

    fig2, ax2 = plt.subplots(figsize=(7.5, 4.8))
    im = ax2.imshow(rmse_mat, cmap="viridis", aspect="auto")
    fig2.colorbar(im, ax=ax2, label="Test RMSE (Tahun)")
    ax2.set_xticks(range(len(restarts)), [str(r) if r < 1000 else "None" for r in restarts])
    ax2.set_yticks(range(len(hidden_dims)), hidden_dims)
    for i in range(len(hidden_dims)):
        for j in range(len(restarts)):
            ax2.text(j, i, f"{rmse_mat[i, j]:.3f}", ha="center", va="center", color="white", fontsize=9)
    ax2.set_xlabel("Restart Interval")
    ax2.set_ylabel("Hidden Units")
    ax2.set_title("Heatmap RMSE Hyperparameter CG Polak-Ribiere", fontweight="bold")
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Conjugate Gradient Method) Heatmap RMSE Hyperparameter.png", dpi=150)
    plt.close(fig2)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
