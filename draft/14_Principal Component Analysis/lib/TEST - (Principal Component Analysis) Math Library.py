import importlib
import sys
from pathlib import Path

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

pca_lib = importlib.import_module("LIBRARY - (Principal Component Analysis) Math Library")
MM = pca_lib.MatrixMath


def run_tests() -> None:
    rng = np.random.RandomState(42)
    X = rng.randn(50, 4)

    Z, _, _ = MM.zscore(X)
    assert np.allclose(Z.mean(axis=0), 0.0, atol=1e-10)
    assert np.allclose(Z.std(axis=0, ddof=1), 1.0, atol=1e-10)

    Xw = MM.winsorize_iqr(np.array([[1.0], [2.0], [3.0], [100.0]]))
    assert Xw[-1, 0] < 100.0

    evals, evecs = MM.eigendecomposition(X)
    cov = MM.covariance_matrix(X)
    assert len(evals) == 4
    assert np.allclose(cov @ evecs, evecs * evals, atol=1e-8)

    T, C, _, evr = MM.pca_transform(X, 2)
    assert T.shape == (50, 2) and C.shape == (2, 4) and np.isclose(evr.sum(), 1.0)

    labels, cents, _ = MM.kmeans(X, 3)
    assert labels.shape == (50,) and cents.shape == (3, 4)
    assert MM.davies_bouldin_score(X, labels) >= 0.0
    assert -1.0 <= MM.silhouette_score(X, labels) <= 1.0

    _, _, _, opt_k = MM.gap_statistic(X, range(1, 5), n_refs=5)
    assert opt_k >= 1
    print("[PASS] Seluruh pengujian PCA Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
