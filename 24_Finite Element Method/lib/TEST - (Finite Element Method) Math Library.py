import importlib
import sys
from pathlib import Path
import numpy as np

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Finite Element Method) Math Library")


def run_tests():
    area, _, _ = math_lib.triangle_area_and_gradients((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    assert abs(area - 0.5) < 1e-12

    ke = math_lib.element_stiffness_2d((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), k=1.0)
    assert ke.shape == (3, 3) and np.allclose(ke.sum(axis=1), 0.0, atol=1e-12)

    coords = math_lib.gen_xy(5, 3)
    elements = math_lib.gen_nod(5, 3)
    assert coords.shape == (15, 2) and elements.shape == (16, 3)

    x = math_lib.solve_linear_gauss([[4.0, 1.0], [1.0, 3.0]], [5.0, 5.0])
    assert abs(x[0] - 10.0 / 11.0) < 1e-9 and abs(x[1] - 15.0 / 11.0) < 1e-9

    print("[PASS] Seluruh pengujian Finite Element Method Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
