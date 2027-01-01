"""Library perhitungan Integral Numerik Metode Trapezoid."""


class TrapezoidIntegrator:
    @staticmethod
    def integrate_intervals(x, y):
        if len(x) != len(y) or len(x) < 2:
            raise ValueError("Panjang x dan y harus sama dan minimal 2 titik.")
        rincian = [0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]) for i in range(len(x) - 1)]
        return sum(rincian), rincian

    @staticmethod
    def integrate_function(func, a, b, n):
        if n < 1:
            raise ValueError("Jumlah pias n minimal 1.")
        h = (b - a) / n
        total = 0.5 * (func(a) + func(b)) + sum(func(a + i * h) for i in range(1, n))
        return total * h


def energi_kumulatif(rincian_energi):
    kumulatif = [0.0]
    total = 0.0
    for val in rincian_energi:
        total += val
        kumulatif.append(total)
    return kumulatif


def perbandingan_riemann_diskret(x, y):
    kiri = [y[i] * (x[i + 1] - x[i]) for i in range(len(x) - 1)]
    kanan = [y[i + 1] * (x[i + 1] - x[i]) for i in range(len(x) - 1)]
    return kiri, kanan
