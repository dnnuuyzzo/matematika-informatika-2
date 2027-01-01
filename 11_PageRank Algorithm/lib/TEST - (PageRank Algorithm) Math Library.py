import importlib
import sys
from pathlib import Path
import numpy as np

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (PageRank Algorithm) Math Library")


def run_tests():
    A = np.array([[0, 1, 0], [1, 0, 1], [1, 0, 0]], dtype=float)
    S = math_lib.build_stochastic_matrix(A)
    assert np.allclose(S.sum(axis=1), 1.0, atol=1e-9)

    G = math_lib.build_google_matrix(S, damping=0.85)
    assert np.allclose(G.sum(axis=1), 1.0, atol=1e-9)

    scores, iters, residuals, hist = math_lib.power_iteration(G, max_iter=100, tol=1e-8)
    assert iters > 0 and residuals[-1] < 1e-8
    assert abs(float(scores.sum()) - 1.0) < 1e-9
    assert hist.shape == (iters + 1, 3)

    hits = math_lib.hits_authority(A)
    assert abs(float(hits.sum()) - 1.0) < 1e-9
    assert math_lib.shannon_entropy(scores) > 0.0

    print("[PASS] Seluruh pengujian PageRank Algorithm Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
