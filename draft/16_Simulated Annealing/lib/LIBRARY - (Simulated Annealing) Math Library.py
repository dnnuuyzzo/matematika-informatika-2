from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, List, Tuple


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def euclidean_distance_3d(p1: Tuple[float, float, float], p2: Tuple[float, float, float]) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2)


def path_loss(
    distance_m: float,
    freq_mhz: float = 2400.0,
    path_loss_exponent: float = 2.0,
    reference_distance_m: float = 1.0,
) -> float:
    d = max(distance_m, reference_distance_m)
    pl_d0 = 20.0 * math.log10(4.0 * math.pi * reference_distance_m * freq_mhz / 299792458.0)
    return pl_d0 + 10.0 * path_loss_exponent * math.log10(d / reference_distance_m)


def rssi(
    distance_m: float,
    freq_mhz: float = 2400.0,
    tx_power_dbm: float = 20.0,
    path_loss_exponent: float = 2.0,
    reference_distance_m: float = 1.0,
) -> float:
    return tx_power_dbm - path_loss(distance_m, freq_mhz, path_loss_exponent, reference_distance_m)


@dataclass
class ReceiverPoint:
    x: float
    y: float
    required_rssi_dbm: float = -70.0


@dataclass
class AccessPoint:
    x: float
    y: float
    tx_power_dbm: float = 20.0


def coverage_score(
    ap: AccessPoint,
    receivers: List[ReceiverPoint],
    freq_mhz: float = 2400.0,
    path_loss_exponent: float = 2.0,
) -> float:
    return multi_ap_coverage([ap], receivers, freq_mhz=freq_mhz, path_loss_exponent=path_loss_exponent)


def cost_function(
    ap: AccessPoint,
    receivers: List[ReceiverPoint],
    freq_mhz: float = 2400.0,
    path_loss_exponent: float = 2.0,
) -> float:
    return 1.0 - coverage_score(ap, receivers, freq_mhz=freq_mhz, path_loss_exponent=path_loss_exponent)


def multi_ap_coverage(
    aps: List[AccessPoint],
    receivers: List[ReceiverPoint],
    freq_mhz: float = 2400.0,
    path_loss_exponent: float = 2.0,
) -> float:
    if not receivers:
        return 0.0
    satisfied = 0
    for r in receivers:
        if any(
            rssi(euclidean_distance((ap.x, ap.y), (r.x, r.y)), freq_mhz, ap.tx_power_dbm, path_loss_exponent) >= r.required_rssi_dbm
            for ap in aps
        ):
            satisfied += 1
    return satisfied / len(receivers)


@dataclass
class SAConfig:
    initial_temp: float = 100.0
    final_temp: float = 1.0
    alpha: float = 0.95
    max_iter_per_temp: int = 100
    step_size: float = 5.0
    bounds_x: Tuple[float, float] = (0.0, 40.0)
    bounds_y: Tuple[float, float] = (0.0, 40.0)


def metropolis_accept(delta_cost: float, temperature: float, rng: random.Random) -> bool:
    if delta_cost < 0:
        return True
    if temperature <= 0:
        return False
    return rng.random() < math.exp(-delta_cost / temperature)


def random_neighbor(
    current: Tuple[float, float],
    step_size: float,
    bounds_x: Tuple[float, float],
    bounds_y: Tuple[float, float],
    rng: random.Random,
) -> Tuple[float, float]:
    nx = max(bounds_x[0], min(bounds_x[1], current[0] + rng.uniform(-step_size, step_size)))
    ny = max(bounds_y[0], min(bounds_y[1], current[1] + rng.uniform(-step_size, step_size)))
    return nx, ny


def simulated_annealing(
    initial_pos: Tuple[float, float],
    cost_fn: Callable[[Tuple[float, float]], float],
    config: SAConfig | None = None,
    seed: int = 42,
) -> Tuple[Tuple[float, float], float, List[float]]:
    config = config or SAConfig()
    rng = random.Random(seed)
    current_pos = initial_pos
    current_cost = cost_fn(current_pos)
    best_pos, best_cost = current_pos, current_cost
    temp = config.initial_temp
    history: List[float] = []

    while temp > config.final_temp:
        for _ in range(config.max_iter_per_temp):
            neighbor = random_neighbor(current_pos, config.step_size, config.bounds_x, config.bounds_y, rng)
            neighbor_cost = cost_fn(neighbor)
            if metropolis_accept(neighbor_cost - current_cost, temp, rng):
                current_pos, current_cost = neighbor, neighbor_cost
                if neighbor_cost < best_cost:
                    best_pos, best_cost = neighbor, neighbor_cost
            history.append(current_cost)
        temp *= config.alpha
    return best_pos, best_cost, history


def render_coverage_map(
    aps: List[AccessPoint],
    receivers: List[ReceiverPoint],
    out_path: str,
    title: str = "Wi-Fi Coverage Map",
    freq_mhz: float = 2400.0,
    path_loss_exponent: float = 2.0,
    grid_size: float = 1.0,
    bounds: Tuple[float, float, float, float] = (0.0, 40.0, 0.0, 40.0),
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    xs = np.arange(bounds[0], bounds[1] + grid_size, grid_size)
    ys = np.arange(bounds[2], bounds[3] + grid_size, grid_size)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = max(
                rssi(euclidean_distance((X[i, j], Y[i, j]), (ap.x, ap.y)), freq_mhz, ap.tx_power_dbm, path_loss_exponent)
                for ap in aps
            )

    fig, ax = plt.subplots(figsize=(8, 6))
    cf = ax.contourf(X, Y, Z, levels=20, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="Best RSSI (dBm)")
    ax.scatter([ap.x for ap in aps], [ap.y for ap in aps], marker="X", color="red", s=140, edgecolors="white", label="Access Point", zorder=5)
    ax.scatter([r.x for r in receivers], [r.y for r in receivers], color="deepskyblue", s=35, edgecolors="black", label="Receiver", zorder=4)
    ax.set_xlabel("X (meter)")
    ax.set_ylabel("Y (meter)")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
