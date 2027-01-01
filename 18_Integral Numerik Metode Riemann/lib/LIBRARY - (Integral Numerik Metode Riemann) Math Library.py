"""Library perhitungan Integral Numerik Metode Riemann dan variasi pias."""


def lebar_pias(a, b, n):
    if n < 1:
        raise ValueError("Jumlah pias n minimal 1.")
    return (b - a) / n


def titik_pias(a, b, n):
    h = lebar_pias(a, b, n)
    return [a + i * h for i in range(n + 1)]


def hitung_polinom(koefisien, x):
    hasil = 0.0
    for i, koef in enumerate(koefisien):
        hasil += koef * (x ** i)
    return hasil


def riemann_kiri(f, a, b, n):
    h = lebar_pias(a, b, n)
    return sum(f(a + i * h) for i in range(n)) * h


def riemann_kanan(f, a, b, n):
    h = lebar_pias(a, b, n)
    return sum(f(a + i * h) for i in range(1, n + 1)) * h


def riemann_tengah(f, a, b, n):
    h = lebar_pias(a, b, n)
    return sum(f(a + (i + 0.5) * h) for i in range(n)) * h


def trapesium_komposit(f, a, b, n):
    h = lebar_pias(a, b, n)
    total = 0.5 * (f(a) + f(b)) + sum(f(a + i * h) for i in range(1, n))
    return total * h


def hitung_luas_trapesium_diskret(tinggi_y, lebar_h):
    if len(tinggi_y) < 2:
        raise ValueError("Minimal 2 titik tinggi diperlukan.")
    jumlah_internal = sum(tinggi_y[1:-1])
    return (lebar_h / 2.0) * (tinggi_y[0] + 2.0 * jumlah_internal + tinggi_y[-1])


def hitung_galat(eksak, aproksimasi):
    return abs(eksak - aproksimasi)


def riemann_divide_and_conquer(f, left, right, delta):
    if (right - left) <= delta:
        mid = 0.5 * (left + right)
        tinggi = f(mid)
        return tinggi * (right - left), [(left, right, mid, tinggi)]
    mid = 0.5 * (left + right)
    luas_kiri, int_kiri = riemann_divide_and_conquer(f, left, mid, delta)
    luas_kanan, int_kanan = riemann_divide_and_conquer(f, mid, right, delta)
    return luas_kiri + luas_kanan, int_kiri + int_kanan
