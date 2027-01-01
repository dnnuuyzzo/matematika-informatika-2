"""Library perhitungan SPL untuk Metode Iterasi Gauss-Seidel dan Jacobi."""


def cek_dominansi_diagonal(A):
    n = len(A)
    rincian = []
    dominan = True
    for i in range(n):
        diag = abs(A[i][i])
        off_diag = sum(abs(A[i][j]) for j in range(n) if j != i)
        ok = diag > off_diag
        if not ok:
            dominan = False
        rincian.append((i + 1, diag, off_diag, ok))
    return dominan, rincian


def _iterasi(A, b, x0, tol, max_iter, gauss_seidel=True):
    n = len(A)
    curr = list(map(float, x0)) if x0 is not None else [0.0] * n
    riwayat = [list(curr)]
    daftar_error = []

    for _ in range(max_iter):
        prev = list(curr)
        baru = list(curr) if gauss_seidel else [0.0] * n
        sumber = baru if gauss_seidel else prev
        for i in range(n):
            if abs(A[i][i]) < 1e-15:
                raise ValueError(f"Elemen diagonal A[{i + 1}][{i + 1}] bernilai nol.")
            sigma = sum(A[i][j] * sumber[j] for j in range(n) if j != i)
            baru[i] = (b[i] - sigma) / A[i][i]
        err = max(abs(baru[i] - prev[i]) for i in range(n))
        curr = baru
        riwayat.append(list(curr))
        daftar_error.append(err)
        if err < tol:
            break
    return curr, riwayat, daftar_error


def iterasi_gauss_seidel(A, b, x0=None, tol=1e-3, max_iter=50):
    return _iterasi(A, b, x0, tol, max_iter, gauss_seidel=True)


def iterasi_jacobi(A, b, x0=None, tol=1e-3, max_iter=50):
    return _iterasi(A, b, x0, tol, max_iter, gauss_seidel=False)


def selesaikan_spl_gauss(A, b):
    """Pembanding solusi eksak memakai Eliminasi Gauss dengan partial pivoting."""
    n = len(A)
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        for r in range(i + 1, n):
            f = M[r][i] / M[i][i]
            for c in range(i, n + 1):
                M[r][c] -= f * M[i][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x


def cek_residu(A, b, x):
    return max(abs(sum(a * xi for a, xi in zip(row, x)) - rhs) for row, rhs in zip(A, b))
