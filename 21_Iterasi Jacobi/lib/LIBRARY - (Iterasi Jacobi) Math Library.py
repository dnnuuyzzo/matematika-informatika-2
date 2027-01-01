"""Library perhitungan metode iteratif Jacobi dan Gauss-Seidel untuk SPL."""

import math


def periksa_dominan_diagonal(A):
    n = len(A)
    for i in range(n):
        diag = abs(A[i][i])
        non_diag = sum(abs(A[i][j]) for j in range(n) if j != i)
        if diag <= non_diag:
            return False
    return True


def norm_l2(x1, x2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(x1, x2)))


def _jalankan_iterasi(A, b, x0, tol, max_iter, gauss_seidel=False):
    n = len(A)
    x = [0.0] * n if x0 is None else [float(v) for v in x0]
    riwayat_x = [list(x)]
    riwayat_error = []

    for _ in range(max_iter):
        x_baru = list(x) if gauss_seidel else [0.0] * n
        sumber = x_baru if gauss_seidel else x
        for i in range(n):
            if abs(A[i][i]) < 1e-15:
                raise ValueError(f"Elemen diagonal A[{i + 1}][{i + 1}] bernilai nol.")
            sigma = sum(A[i][j] * sumber[j] for j in range(n) if j != i)
            x_baru[i] = (b[i] - sigma) / A[i][i]

        err = norm_l2(x_baru, x)
        riwayat_x.append(list(x_baru))
        riwayat_error.append(err)

        if err < tol:
            return x_baru, riwayat_x, riwayat_error
        if err > 1e10:
            raise RuntimeError("Divergensi terdeteksi: galat melebihi batas.")
        x = x_baru

    return x, riwayat_x, riwayat_error


def iterasi_jacobi(A, b, x0=None, tol=1e-5, max_iter=50):
    return _jalankan_iterasi(A, b, x0, tol, max_iter, gauss_seidel=False)


def iterasi_gauss_seidel(A, b, x0=None, tol=1e-5, max_iter=50):
    return _jalankan_iterasi(A, b, x0, tol, max_iter, gauss_seidel=True)


def cek_residu(A, b, solusi):
    return max(abs(sum(a * x for a, x in zip(row, solusi)) - rhs) for row, rhs in zip(A, b))
