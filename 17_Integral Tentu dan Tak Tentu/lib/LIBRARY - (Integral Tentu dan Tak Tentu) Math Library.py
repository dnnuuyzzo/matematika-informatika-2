"""Library perhitungan Integral Tentu, Tak Tentu, dan Volume Benda Putar."""

import math


def linspace(awal, akhir, jumlah=100):
    if jumlah < 2:
        return [float(awal)]
    step = (akhir - awal) / (jumlah - 1)
    return [awal + i * step for i in range(jumlah)]


def antiturunan_polinomial(koefisien):
    """Mengembalikan koefisien antiturunan F(x) dari polinomial sum(c_i * x^i), dengan C=0."""
    return [0.0] + [c / (i + 1) for i, c in enumerate(koefisien)]


def evaluasi_polinomial(koefisien, x):
    hasil = 0.0
    for pangkat in range(len(koefisien) - 1, -1, -1):
        hasil = hasil * x + koefisien[pangkat]
    return hasil


def integral_tentu_polinomial(koefisien, a, b):
    """Menghitung integral tentu polinomial memakai Teorema Dasar Kalkulus."""
    anti = antiturunan_polinomial(koefisien)
    return evaluasi_polinomial(anti, b) - evaluasi_polinomial(anti, a)


def jumlah_riemann_kiri(f, a, b, n):
    dx = (b - a) / n
    return sum(f(a + i * dx) for i in range(n)) * dx


def jumlah_riemann_kanan(f, a, b, n):
    dx = (b - a) / n
    return sum(f(a + i * dx) for i in range(1, n + 1)) * dx


def integral_simpson(f, a, b, n=1000):
    """Menghitung integral tentu menggunakan aturan Simpson 1/3 komposit."""
    if n < 2:
        n = 2
    if n % 2 == 1:
        n += 1
    dx = (b - a) / n
    total = f(a) + f(b)
    for i in range(1, n):
        bobot = 4.0 if i % 2 == 1 else 2.0
        total += bobot * f(a + i * dx)
    return total * (dx / 3.0)


def volume_cakram(f, a, b, n=1000):
    """Volume benda putar mengelilingi sumbu-X menggunakan metode cakram."""
    return math.pi * integral_simpson(lambda x: f(x) ** 2, a, b, n)


def volume_cincin(f_luar, f_dalam, a, b, n=1000):
    """Volume benda putar antara dua kurva mengelilingi sumbu-X (metode cincin)."""
    return math.pi * integral_simpson(lambda x: f_luar(x) ** 2 - f_dalam(x) ** 2, a, b, n)


def volume_kulit_tabung(f, a, b, n=1000):
    """Volume benda putar mengelilingi sumbu-Y menggunakan metode kulit tabung."""
    return 2.0 * math.pi * integral_simpson(lambda x: x * f(x), a, b, n)


def galat_relatif_persen(nilai_uji, nilai_acuan):
    if abs(nilai_acuan) < 1e-15:
        return 0.0
    return abs(nilai_uji - nilai_acuan) / abs(nilai_acuan) * 100.0
