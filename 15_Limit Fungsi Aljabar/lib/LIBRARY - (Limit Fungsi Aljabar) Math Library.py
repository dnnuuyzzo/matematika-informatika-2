import math
from typing import Callable, List, Tuple


class KalkulatorLimit:
    @staticmethod
    def evaluasi_fungsi(fungsi: str | Callable[[float], float], x_val: float) -> float:
        try:
            if callable(fungsi):
                y_val = fungsi(x_val)
            else:
                expr = fungsi.replace(" ", "").replace("^", "**")
                expr = expr.replace("sin", "math.sin").replace("cos", "math.cos").replace("tan", "math.tan")
                y_val = eval(f"lambda x: {expr}", {"math": math})(x_val)
            return float("nan") if isinstance(y_val, complex) else float(y_val)
        except (ZeroDivisionError, ValueError, OverflowError):
            return float("nan")

    @staticmethod
    def hitung_limit_sepihak(
        fungsi: str | Callable[[float], float],
        c_val: float,
        arah: str = "kiri",
        h_awal: float = 0.1,
        n_langkah: int = 6,
    ) -> List[Tuple[float, float, float]]:
        hasil = []
        for i in range(1, n_langkah + 1):
            h = h_awal / (10 ** (i - 1))
            x = (c_val - h) if arah == "kiri" else (c_val + h)
            hasil.append((h, x, KalkulatorLimit.evaluasi_fungsi(fungsi, x)))
        return hasil

    @staticmethod
    def hitung_limit_titik(fungsi: str | Callable[[float], float], c_val: float, toleransi: float = 1e-4) -> float:
        val_kiri = KalkulatorLimit.hitung_limit_sepihak(fungsi, c_val, "kiri")[-1][2]
        val_kanan = KalkulatorLimit.hitung_limit_sepihak(fungsi, c_val, "kanan")[-1][2]
        if math.isnan(val_kiri) or math.isnan(val_kanan):
            return float("nan")
        return (val_kiri + val_kanan) / 2.0 if abs(val_kiri - val_kanan) < toleransi else float("nan")

    @staticmethod
    def hitung_limit_tak_hingga(fungsi: str | Callable[[float], float], positif: bool = True, n_langkah: int = 6) -> float:
        nilai_akhir = float("nan")
        for i in range(1, n_langkah + 1):
            x = (10 ** i) if positif else -(10 ** i)
            nilai_akhir = KalkulatorLimit.evaluasi_fungsi(fungsi, x)
        return nilai_akhir

    @staticmethod
    def hitung_daya_lensa(fokus_meter: float) -> Tuple[float, float]:
        teoretis = 1.0 / fokus_meter
        return teoretis, round(teoretis * 4.0) / 4.0
