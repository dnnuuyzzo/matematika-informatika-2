import importlib
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

svd_lib = importlib.import_module("LIBRARY - (Singular Value Decomposition) Math Library")


def print_matrix(name: str, mat) -> None:
    print(f"\n{name}:")
    for row in mat:
        print(" ", [round(float(x), 4) for x in row])


def main() -> None:
    A_2x3 = [[3.0, 1.0, 1.0], [-1.0, 3.0, 1.0]]
    U, Sigma, VT = svd_lib.svd_2x3(A_2x3)
    print("SIMULASI SVD MANUAL (MATRIKS 2x3):")
    print_matrix("Matriks A", A_2x3)
    print_matrix("Matriks U", U)
    print_matrix("Matriks Sigma", Sigma)
    print_matrix("Matriks V^T", VT)

    A_3x2 = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    Ug, svals, VTg = svd_lib.svd_manual_general(A_3x2)
    A_rec = svd_lib.reconstruct_svd(Ug, svals, VTg)
    err = svd_lib.frobenius_norm([[a - b for a, b in zip(r1, r2)] for r1, r2 in zip(A_3x2, A_rec)])
    print(f"\nSIMULASI SVD UMUM (MATRIKS 3x2) | Singular values={[round(s, 4) for s in svals]} | Galat Rekonstruksi={err:.2e}")


if __name__ == "__main__":
    main()
