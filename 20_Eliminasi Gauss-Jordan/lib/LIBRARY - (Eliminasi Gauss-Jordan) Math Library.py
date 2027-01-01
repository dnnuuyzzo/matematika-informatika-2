"""Library perhitungan Eliminasi Gauss-Jordan (RREF, invers, dan residu)."""


def buat_augmented(A, b):
    if len(A) != len(b) or len(A) == 0:
        raise ValueError("Jumlah baris A harus sama dengan panjang vektor b dan tidak kosong.")
    return [list(map(float, row)) + [float(rhs)] for row, rhs in zip(A, b)]


def eliminasi_gauss_jordan(A, b, tol=1e-12):
    """Mengubah [A|b] menjadi bentuk eselon baris tereduksi (RREF) dan mengembalikan (M_rref, langkah)."""
    M = buat_augmented(A, b)
    m = len(M)
    n = len(A[0])
    langkah = []

    r = 0
    for c in range(n):
        if r >= m:
            break
        pivot_row = max(range(r, m), key=lambda i: abs(M[i][c]))
        if abs(M[pivot_row][c]) < tol:
            continue
        if pivot_row != r:
            M[r], M[pivot_row] = M[pivot_row], M[r]
            langkah.append(f"Tukar B{r + 1} <-> B{pivot_row + 1}")

        pivot_val = M[r][c]
        if abs(pivot_val - 1.0) > tol:
            M[r] = [val / pivot_val for val in M[r]]
            langkah.append(f"B{r + 1} <- B{r + 1} / {pivot_val:.4f}")

        for i in range(m):
            if i != r and abs(M[i][c]) > tol:
                faktor = M[i][c]
                M[i] = [M[i][j] - faktor * M[r][j] for j in range(len(M[0]))]
                langkah.append(f"B{i + 1} <- B{i + 1} - ({faktor:.4f})*B{r + 1}")
        r += 1

    return M, langkah


def selesaikan_spl(A, b, tol=1e-12):
    M_rref, langkah = eliminasi_gauss_jordan(A, b, tol=tol)
    solusi = [row[-1] for row in M_rref]
    return solusi, M_rref, langkah


def invers_matriks(A, tol=1e-12):
    """Menghitung invers matriks persegi A menggunakan Gauss-Jordan [A|I] -> [I|A^-1]."""
    n = len(A)
    if n == 0 or any(len(row) != n for row in A):
        raise ValueError("Matriks A harus persegi dan tidak kosong.")
    M = [list(map(float, A[i])) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for i in range(n):
        pivot_row = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[pivot_row][i]) < tol:
            raise ValueError("Matriks singuler; tidak memiliki invers.")
        if pivot_row != i:
            M[i], M[pivot_row] = M[pivot_row], M[i]
        pivot = M[i][i]
        M[i] = [v / pivot for v in M[i]]
        for r in range(n):
            if r != i and abs(M[r][i]) > tol:
                faktor = M[r][i]
                M[r] = [M[r][c] - faktor * M[i][c] for c in range(2 * n)]

    return [row[n:] for row in M]


def cek_residu(A, b, solusi):
    return max(abs(sum(a * x for a, x in zip(row, solusi)) - rhs) for row, rhs in zip(A, b))
