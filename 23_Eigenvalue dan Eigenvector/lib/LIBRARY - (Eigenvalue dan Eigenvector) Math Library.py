"""Library perhitungan Eigenvalue, Eigenvector, Jacobi Simetris, dan AHP."""

import math


def buat_matriks_identitas(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def perkalian_matriks(a, b):
    baris_a, kolom_a = len(a), len(a[0])
    baris_b, kolom_b = len(b), len(b[0])
    if kolom_a != baris_b:
        raise ValueError("Dimensi matriks tidak cocok untuk perkalian.")
    return [[sum(a[i][k] * b[k][j] for k in range(kolom_a)) for j in range(kolom_b)] for i in range(baris_a)]


def transpose_matriks(m):
    return [[m[i][j] for i in range(len(m))] for j in range(len(m[0]))]


def power_iteration(matriks, max_iter=1000, tol=1e-9):
    """Mencari nilai eigen dominan dan vektor eigennya menggunakan Power Iteration."""
    n = len(matriks)
    b = [1.0 / math.sqrt(n)] * n
    lambda_prev = 0.0

    for _ in range(max_iter):
        b_new = [sum(matriks[i][j] * b[j] for j in range(n)) for i in range(n)]
        norma = math.sqrt(sum(v * v for v in b_new))
        if norma < 1e-15:
            break
        b_next = [v / norma for v in b_new]
        ab = [sum(matriks[i][j] * b_next[j] for j in range(n)) for i in range(n)]
        lambda_curr = sum(b_next[i] * ab[i] for i in range(n))
        b = b_next
        if abs(lambda_curr - lambda_prev) < tol:
            lambda_prev = lambda_curr
            break
        lambda_prev = lambda_curr

    return lambda_prev, b


def jacobi_eigen_simetris(matriks, max_iter=200, tol=1e-10):
    """Menghitung seluruh eigenvalue dan eigenvector matriks simetris dengan rotasi Jacobi."""
    n = len(matriks)
    A = [list(map(float, row)) for row in matriks]
    V = buat_matriks_identitas(n)

    for _ in range(max_iter * n * n):
        p, q, max_val = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(A[i][j]) > max_val:
                    max_val = abs(A[i][j])
                    p, q = i, j
        if max_val < tol:
            break

        if abs(A[p][p] - A[q][q]) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * A[p][q], A[q][q] - A[p][p])
        c, s = math.cos(theta), math.sin(theta)

        app, aqq, apq = A[p][p], A[q][q], A[p][q]
        A[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        A[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        A[p][q] = A[q][p] = 0.0

        for k in range(n):
            if k != p and k != q:
                akp, akq = A[k][p], A[k][q]
                A[k][p] = A[p][k] = c * akp - s * akq
                A[k][q] = A[q][k] = s * akp + c * akq

        for k in range(n):
            vkp, vkq = V[k][p], V[k][q]
            V[k][p] = c * vkp - s * vkq
            V[k][q] = s * vkp + c * vkq

    eigenvalues = [A[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: eigenvalues[i], reverse=True)
    evals_sorted = [eigenvalues[i] for i in order]
    evecs_sorted = [[V[r][i] for i in order] for r in range(n)]
    return evals_sorted, evecs_sorted


def hitung_bobot_ahp(matriks_perbandingan):
    """Menghitung bobot prioritas AHP, lambda_max, CI, dan CR."""
    n = len(matriks_perbandingan)
    jumlah_kolom = [sum(matriks_perbandingan[i][j] for i in range(n)) for j in range(n)]
    norm = [[matriks_perbandingan[i][j] / jumlah_kolom[j] for j in range(n)] for i in range(n)]
    bobot = [sum(norm[i]) / n for i in range(n)]

    ax = [sum(matriks_perbandingan[i][j] * bobot[j] for j in range(n)) for i in range(n)]
    lambda_max = sum(ax[i] / bobot[i] for i in range(n)) / n
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri_tabel = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
    ri = ri_tabel.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0
    return bobot, lambda_max, ci, cr


def matriks_kovarians(X):
    """Menghitung matriks kovarians sampel dari dataset X (n_sampel x n_fitur)."""
    n_sampel = len(X)
    n_fitur = len(X[0])
    mean = [sum(row[j] for row in X) / n_sampel for j in range(n_fitur)]
    X_centered = [[row[j] - mean[j] for j in range(n_fitur)] for row in X]
    cov = [[0.0] * n_fitur for _ in range(n_fitur)]
    for i in range(n_fitur):
        for j in range(i, n_fitur):
            val = sum(X_centered[k][i] * X_centered[k][j] for k in range(n_sampel)) / (n_sampel - 1)
            cov[i][j] = cov[j][i] = val
    return cov, mean, X_centered
