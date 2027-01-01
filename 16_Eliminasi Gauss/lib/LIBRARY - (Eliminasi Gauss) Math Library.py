"""Library perhitungan aljabar linier untuk metode Eliminasi Gauss."""


def salin_matriks(matriks):
    return [list(map(float, baris)) for baris in matriks]


def validasi_spl(A, b):
    n = len(A)
    if n == 0:
        raise ValueError("Matriks A tidak boleh kosong.")
    for baris in A:
        if len(baris) != n:
            raise ValueError("Matriks A harus berbentuk persegi (n x n).")
    if len(b) != n:
        raise ValueError("Panjang vektor b harus sama dengan ordo matriks A.")
    return n


def buat_augmented(A, b):
    validasi_spl(A, b)
    return [list(map(float, baris_a)) + [float(nilai_b)] for baris_a, nilai_b in zip(A, b)]


def eliminasi_maju(matriks_augmented, catat_riwayat=True, tol=1e-12):
    M = salin_matriks(matriks_augmented)
    n = len(M)
    riwayat = [] if catat_riwayat else None

    for i in range(n):
        baris_pivot = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[baris_pivot][i]) < tol:
            raise ValueError(f"Pivot kolom ke-{i + 1} mendekati nol; sistem tidak memiliki solusi unik.")

        if baris_pivot != i:
            M[i], M[baris_pivot] = M[baris_pivot], M[i]
            if catat_riwayat:
                riwayat.append(f"P{i + 1}<->P{baris_pivot + 1}")

        pivot = M[i][i]
        for r in range(i + 1, n):
            if abs(M[r][i]) > tol:
                faktor = M[r][i] / pivot
                for c in range(i, n + 1):
                    M[r][c] -= faktor * M[i][c]
                if catat_riwayat:
                    riwayat.append(f"R{r + 1} <- R{r + 1} - ({faktor:.4f})*R{i + 1}")

    return M, riwayat


def substitusi_balik(matriks_segitiga_atas, tol=1e-12):
    M = matriks_segitiga_atas
    n = len(M)
    solusi = [0.0] * n

    for i in range(n - 1, -1, -1):
        if abs(M[i][i]) < tol:
            raise ValueError(f"Pivot diagonal ke-{i + 1} bernilai nol.")
        jumlah = sum(M[i][j] * solusi[j] for j in range(i + 1, n))
        solusi[i] = (M[i][n] - jumlah) / M[i][i]

    return solusi


def selesaikan_spl(A, b, catat_riwayat=True):
    """Menyelesaikan Ax = b memakai Eliminasi Gauss dengan partial pivoting."""
    aug_awal = buat_augmented(A, b)
    eselon, riwayat = eliminasi_maju(aug_awal, catat_riwayat=catat_riwayat)
    solusi = substitusi_balik(eselon)
    return solusi, aug_awal, eselon, riwayat


def gauss_jordan(A, b, tol=1e-12):
    """Menyelesaikan Ax = b menjadi bentuk eselon baris tereduksi."""
    n = validasi_spl(A, b)
    M = buat_augmented(A, b)

    for i in range(n):
        baris_pivot = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[baris_pivot][i]) < tol:
            raise ValueError(f"Pivot kolom ke-{i + 1} mendekati nol.")
        if baris_pivot != i:
            M[i], M[baris_pivot] = M[baris_pivot], M[i]

        pivot = M[i][i]
        M[i] = [v / pivot for v in M[i]]
        for r in range(n):
            if r != i and abs(M[r][i]) > tol:
                faktor = M[r][i]
                M[r] = [M[r][c] - faktor * M[i][c] for c in range(n + 1)]

    return [M[i][n] for i in range(n)]


def determinan(matriks, tol=1e-12):
    """Menghitung determinan matriks persegi via reduksi baris."""
    n = validasi_spl(matriks, [0.0] * len(matriks))
    M = salin_matriks(matriks)
    det = 1.0
    for i in range(n):
        baris_pivot = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[baris_pivot][i]) < tol:
            return 0.0
        if baris_pivot != i:
            M[i], M[baris_pivot] = M[baris_pivot], M[i]
            det = -det
        det *= M[i][i]
        for r in range(i + 1, n):
            faktor = M[r][i] / M[i][i]
            for c in range(i, n):
                M[r][c] -= faktor * M[i][c]
    return det


def perkalian_matriks_vektor(A, x):
    return [sum(a_ij * x_j for a_ij, x_j in zip(baris, x)) for baris in A]


def cek_residu(A, b, solusi):
    ax = perkalian_matriks_vektor(A, solusi)
    return max(abs(ax_i - b_i) for ax_i, b_i in zip(ax, b))
