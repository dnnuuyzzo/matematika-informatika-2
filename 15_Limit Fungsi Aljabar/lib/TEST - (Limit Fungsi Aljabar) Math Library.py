import importlib
import math
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

lim = importlib.import_module("LIBRARY - (Limit Fungsi Aljabar) Math Library")
KL = lim.KalkulatorLimit


def run_tests() -> None:
    assert abs(KL.hitung_limit_titik("x**2 + 2*x - 1", 2.0) - 7.0) < 1e-4
    assert abs(KL.hitung_limit_titik("(x**2 - 4)/(x - 2)", 2.0) - 4.0) < 1e-4
    assert math.isnan(KL.hitung_limit_titik("1/(x - 3)", 3.0))
    assert abs(KL.hitung_limit_titik("sin(x)/x", 0.0) - 1.0) < 1e-4
    assert abs(KL.hitung_limit_tak_hingga("(3*x**2 + 5*x - 2)/(2*x**2 - 7*x + 3)", positif=True) - 1.5) < 1e-3
    p_teo, p_kom = KL.hitung_daya_lensa(0.8)
    assert math.isclose(p_teo, 1.25) and math.isclose(p_kom, 1.25)
    print("[PASS] Seluruh pengujian Limit Fungsi Aljabar Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
