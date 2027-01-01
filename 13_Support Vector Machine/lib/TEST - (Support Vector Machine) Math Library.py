import importlib
import sys
from pathlib import Path

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

svm_lib = importlib.import_module("LIBRARY - (Support Vector Machine) Math Library")


def run_tests() -> None:
    X = np.array([[0.0, 0.0], [0.5, 0.2], [5.0, 5.0], [5.4, 4.8]])
    y = np.array([1, 1, -1, -1])

    scaler = svm_lib.ManualStandardScaler()
    Xs = scaler.fit_transform(X)
    assert np.allclose(Xs.mean(axis=0), 0.0, atol=1e-10)

    K = svm_lib.rbf_kernel_matrix(Xs, Xs, gamma=0.5)
    assert K.shape == (4, 4) and np.allclose(np.diag(K), 1.0)

    model = svm_lib.ManualScratchKernelSVM(C=1.0, gamma=0.5, epochs=150, seed=42).fit(Xs, y)
    preds = model.predict(Xs)
    m = svm_lib.hitung_metrik_klasifikasi(y, preds, target_class=-1)
    assert m["accuracy"] == 1.0 and m["f1"] == 1.0
    assert model.history_loss_[-1] < model.history_loss_[0]
    print("[PASS] Seluruh pengujian Support Vector Machine Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
