from __future__ import annotations

from typing import List, Sequence


def diff_forward(data: Sequence[float], dt: float = 1.0) -> List[float]:
    if len(data) < 2:
        return []
    return [(data[i + 1] - data[i]) / dt for i in range(len(data) - 1)]


def diff_backward(data: Sequence[float], dt: float = 1.0) -> List[float]:
    if len(data) < 2:
        return []
    return [(data[i] - data[i - 1]) / dt for i in range(1, len(data))]


def diff_central(data: Sequence[float], dt: float = 1.0) -> List[float]:
    n = len(data)
    if n < 3:
        return diff_forward(data, dt)
    res = [(data[1] - data[0]) / dt]
    res.extend((data[i + 1] - data[i - 1]) / (2.0 * dt) for i in range(1, n - 1))
    res.append((data[-1] - data[-2]) / dt)
    return res


def diff_second_central(data: Sequence[float], dt: float = 1.0) -> List[float]:
    if len(data) < 3:
        return []
    dt2 = dt * dt
    return [(data[i + 1] - 2.0 * data[i] + data[i - 1]) / dt2 for i in range(1, len(data) - 1)]


def hitung_mean(data: Sequence[float]) -> float:
    valid = [float(x) for x in data if x is not None and x == x]
    return sum(valid) / len(valid) if valid else 0.0


def hitung_std(data: Sequence[float], sample: bool = True) -> float:
    valid = [float(x) for x in data if x is not None and x == x]
    n = len(valid)
    if n <= (1 if sample else 0):
        return 0.0
    m = hitung_mean(valid)
    var = sum((x - m) ** 2 for x in valid) / (n - (1 if sample else 0))
    return var ** 0.5


def hitung_median(data: Sequence[float]) -> float:
    valid = sorted(float(x) for x in data if x is not None and x == x)
    n = len(valid)
    if n == 0:
        return 0.0
    mid = n // 2
    return valid[mid] if n % 2 == 1 else (valid[mid - 1] + valid[mid]) / 2.0


def hitung_mad(data: Sequence[float]) -> float:
    valid = [float(x) for x in data if x is not None and x == x]
    if not valid:
        return 0.0
    med = hitung_median(valid)
    return hitung_median([abs(x - med) for x in valid])


def imputasi_mean(data: Sequence[float]) -> List[float]:
    m = hitung_mean(data)
    return [m if (x is None or x != x) else float(x) for x in data]


def moving_average(data: Sequence[float], window: int = 3) -> List[float]:
    n = len(data)
    if window <= 1 or n == 0:
        return [float(x) for x in data]
    half = window // 2
    res = []
    for i in range(n):
        chunk = [float(data[j]) for j in range(max(0, i - half), min(n, i + half + 1)) if data[j] is not None and data[j] == data[j]]
        res.append(sum(chunk) / len(chunk) if chunk else 0.0)
    return res
