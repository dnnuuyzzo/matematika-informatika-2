import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass
class StepTrace:
    k: int
    z: float
    x_pred: float
    p_pred: float
    gain: float
    residual: float
    x_est: float
    p_est: float


class KalmanFilter1D:
    def __init__(self, q: float = 1e-5, r: float = 1e-3, x0: float = 0.0, p0: float = 1.0) -> None:
        if q < 0 or r <= 0:
            raise ValueError("Parameter harus memenuhi q >= 0 dan r > 0.")
        self.q = q
        self.r = r
        self.x = x0
        self.p = p0

    def update(self, z: float, k: int = 0) -> StepTrace:
        x_pred = self.x
        p_pred = self.p + self.q
        gain = p_pred / (p_pred + self.r)
        residual = z - x_pred
        x_est = x_pred + gain * residual
        p_est = (1.0 - gain) * p_pred
        self.x = x_est
        self.p = p_est
        return StepTrace(k, z, x_pred, p_pred, gain, residual, x_est, p_est)

    def batch_filter(self, measurements: Sequence[float]) -> List[float]:
        return [self.update(z, idx).x_est for idx, z in enumerate(measurements, start=1)]

    def batch_filter_with_trace(self, measurements: Sequence[float]) -> Tuple[List[float], List[StepTrace]]:
        traces = [self.update(z, idx) for idx, z in enumerate(measurements, start=1)]
        return [t.x_est for t in traces], traces


def moving_average(data: Sequence[float], window: int) -> List[float]:
    if window < 1:
        raise ValueError("Ukuran window harus >= 1.")
    return [sum(data[max(0, i - window + 1) : i + 1]) / len(data[max(0, i - window + 1) : i + 1]) for i in range(len(data))]


def rmse(true_vals: Sequence[float], est_vals: Sequence[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(true_vals, est_vals)) / len(true_vals))


def mae(true_vals: Sequence[float], est_vals: Sequence[float]) -> float:
    return sum(abs(a - b) for a, b in zip(true_vals, est_vals)) / len(true_vals)
