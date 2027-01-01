import importlib
import sys
from pathlib import Path
import numpy as np

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Backpropagation) Math Library")


def run_tests():
    scaler = math_lib.MinMaxScalerManual()
    scaled = scaler.fit_transform([[10.0, 20.0], [30.0, 60.0]])
    assert np.allclose(scaled, [[0.0, 0.0], [1.0, 1.0]])
    assert np.allclose(scaler.inverse_transform(scaled), [[10.0, 20.0], [30.0, 60.0]])

    assert abs(math_lib.sigmoid(0.0) - 0.5) < 1e-12
    assert abs(math_lib.sigmoid_derivative(0.0) - 0.25) < 1e-12
    assert abs(math_lib.hitung_rmse([1.0, 2.0], [1.0, 4.0]) - np.sqrt(2.0)) < 1e-12

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(120, 2))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5
    model = math_lib.SimpleBPNN(n_input=2, n_hidden=8, learning_rate=0.05, seed=0)
    model.fit(X, y, epochs=400)
    assert model.loss_history[-1] < model.loss_history[0]
    assert math_lib.hitung_rmse(y, model.predict(X)) < 0.2

    print("[PASS] Seluruh pengujian Backpropagation Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
