import math
from typing import Callable, Dict, List, Optional, Tuple


def validate_lcm_params(a: int, c: int, m: int, z0: int) -> None:
    if m <= 0:
        raise ValueError("Modulus m harus > 0")
    if not (0 <= z0 < m) or not (0 <= a < m) or not (0 <= c < m):
        raise ValueError("Parameter a, c, z0 harus berada pada rentang [0, m).")


def lcm_generate(n: int, a: int, c: int, m: int, z0: int) -> List[int]:
    validate_lcm_params(a, c, m, z0)
    z_prev = z0
    seq = []
    for _ in range(n):
        z_prev = (a * z_prev + c) % m
        seq.append(z_prev)
    return seq


def lcm_normalize(sequence: List[int], m: int) -> List[float]:
    return [z / m for z in sequence]


def lcm_period_length(a: int, c: int, m: int, z0: int) -> int:
    validate_lcm_params(a, c, m, z0)
    seen, z, idx = {}, z0, 0
    while z not in seen:
        seen[z] = idx
        z = (a * z + c) % m
        idx += 1
    return idx - seen[z]


def is_full_period(a: int, c: int, m: int) -> bool:
    if math.gcd(c, m) != 1:
        return False
    num, d, factors = m, 2, set()
    while d * d <= num:
        while num % d == 0:
            factors.add(d)
            num //= d
        d += 1
    if num > 1:
        factors.add(num)
    if any((a - 1) % p != 0 for p in factors):
        return False
    return not (m % 4 == 0 and (a - 1) % 4 != 0)


def build_empirical_table(values: List[int], round_dp: Optional[int] = 3) -> List[Dict]:
    total = sum(values)
    if total <= 0:
        raise ValueError("Total frekuensi harus > 0")
    table, cum = [], 0.0
    for idx, val in enumerate(values):
        dp = round(val / total, round_dp) if round_dp is not None else val / total
        cum = round(cum + dp, round_dp) if round_dp is not None else cum + dp
        if idx == 0:
            low = 0.0
        else:
            step = (10 ** (-round_dp)) if round_dp is not None else 0.0
            low = round(table[-1]["high"] + step, round_dp) if round_dp is not None else table[-1]["high"]
        table.append({"index": idx, "value": val, "DP": dp, "DK": cum, "low": low, "high": cum})
    return table


def inverse_transform_sample(table: List[Dict], u: float) -> int:
    for row in table:
        if row["low"] <= u <= row["high"]:
            return row["value"]
    for row in table:
        if u <= row["high"]:
            return row["value"]
    return table[-1]["value"]


def compute_metrics(y_true: List[float], y_pred: List[float]) -> Dict[str, float]:
    n = len(y_true)
    if n == 0:
        return {}
    sum_true, sum_pred = sum(y_true), sum(y_pred)
    max_tot = max(sum_true, sum_pred)
    acc = (min(sum_true, sum_pred) / max_tot) * 100.0 if max_tot > 0 else 0.0
    abs_err = [abs(t - p) for t, p in zip(y_true, y_pred)]
    return {
        "Total_Pred": sum_pred,
        "Total_Real": sum_true,
        "Akurasi_%": acc,
        "MAE": sum(abs_err) / n,
        "RMSE": math.sqrt(sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / n),
        "MAPE_%": (sum(e / t if t > 0 else 0.0 for e, t in zip(abs_err, y_true)) / n) * 100.0,
    }


def normal_cdf(x: float, mean: float, std: float) -> float:
    return 0.5 * (1.0 + math.erf((x - mean) / (std * math.sqrt(2.0))))


def ks_statistic_scratch(data: List[float]) -> Tuple[float, float, float]:
    n = len(data)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = sum(data) / n
    var = sum((x - mean_val) ** 2 for x in data) / (n - 1) if n > 1 else 0.0
    std_val = math.sqrt(var) if var > 0 else 0.0
    if std_val == 0:
        return 0.0, mean_val, std_val
    d_max = 0.0
    for i, x in enumerate(sorted(data), start=1):
        f_theo = normal_cdf(x, mean_val, std_val)
        d_max = max(d_max, abs(i / n - f_theo), abs((i - 1) / n - f_theo))
    return d_max, mean_val, std_val


def ks_test_result(data: List[float], alpha: float = 0.05) -> Dict:
    d_max, mean_val, std_val = ks_statistic_scratch(data)
    n = len(data)
    if n == 0 or d_max == 0:
        p_val = 1.0
    else:
        p_val = 0.0
        for k in range(1, 100):
            term = (-1) ** (k - 1) * math.exp(-2.0 * k * k * d_max * d_max * n)
            p_val += 2.0 * term
            if abs(term) < 1e-12:
                break
        p_val = max(0.0, min(1.0, p_val))
    return {"mean": mean_val, "std": std_val, "ks_statistic": d_max, "p_value": p_val, "alpha": alpha, "is_normal": p_val > alpha}


def _uniform_stream(n: int, seed: int = 42) -> List[float]:
    state = seed
    out = []
    for _ in range(n):
        state = (1664525 * state + 1013904223) % (2**32)
        out.append(state / (2**32))
    return out


def monte_carlo_integrate_1d(func: Callable[[float], float], a: float, b: float, n_samples: int = 10000, seed: int = 42) -> Tuple[float, float]:
    """Estimasi integral tentu int_a^b f(x) dx beserta standard error."""
    us = _uniform_stream(n_samples, seed)
    vals = [func(a + (b - a) * u) for u in us]
    mean_v = sum(vals) / n_samples
    var_v = sum((v - mean_v) ** 2 for v in vals) / max(n_samples - 1, 1)
    width = b - a
    return width * mean_v, width * math.sqrt(var_v / n_samples)


def estimate_pi(n_samples: int = 5000, seed: int = 42) -> float:
    us = _uniform_stream(2 * n_samples, seed)
    inside = sum(1 for i in range(n_samples) if us[2 * i] ** 2 + us[2 * i + 1] ** 2 <= 1.0)
    return 4.0 * inside / n_samples
