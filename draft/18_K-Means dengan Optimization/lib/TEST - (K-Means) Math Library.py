import importlib
import math
import sys
from pathlib import Path

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

km = importlib.import_module("LIBRARY - (K-Means) Math Library")


def run_tests() -> None:
    assert math.isclose(km.euclidean_distance([0, 0], [3, 4]), 5.0, abs_tol=1e-9)

    X = np.array([[1.0, 1.0], [1.2, 1.1], [10.0, 10.0], [10.3, 9.8], [20.0, 20.0], [20.2, 19.9]])
    scaler = km.StandardScalerScratch()
    Xs = scaler.fit_transform(X)
    assert np.allclose(Xs.mean(axis=0), 0.0, atol=1e-10)

    model = km.KMeansScratch(k=3, random_state=42).fit(Xs)
    assert len(np.unique(model.labels_)) == 3
    assert model.wcss_ < 0.2
    assert km.silhouette_score(Xs, model.labels_) > 0.8
    assert km.davies_bouldin_score(Xs, model.labels_) < 0.3
    assert km.calinski_harabasz_score(Xs, model.labels_) > 50.0
    print("[PASS] Seluruh pengujian K-Means Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
