from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class OscillatorParams:
    m: float = 1.5        # Mengikuti cuplikan kode jurnal (narasi menyebut 5.0)
    k: float = 26.8       # N/m
    b: float = 0.9        # Ns/m
    x0: float = 0.56      # m
    v0: float = 10.0      # m/s
    beta_cubic: float = 0.0   # Non-linearitas pegas (Duffing: k*x + beta*x^3)
    force_amp: float = 0.0    # Gaya eksitasi eksternal
    force_freq: float = 0.0   # Frekuensi eksitasi (rad/s)


def linear_damped_ode(params: OscillatorParams):
    def f(t: float, y: np.ndarray) -> np.ndarray:
        x, v = y[0], y[1]
        drive = params.force_amp * np.cos(params.force_freq * t)
        dvdt = -(params.b / params.m) * v - (params.k / params.m) * x + drive / params.m
        return np.array([v, dvdt], dtype=float)
    return f


def duffing_damped_ode(params: OscillatorParams):
    def f(t: float, y: np.ndarray) -> np.ndarray:
        x, v = y[0], y[1]
        restoring = params.k * x + params.beta_cubic * (x ** 3)
        drive = params.force_amp * np.cos(params.force_freq * t)
        dvdt = -(params.b / params.m) * v - restoring / params.m + drive / params.m
        return np.array([v, dvdt], dtype=float)
    return f


def exact_underdamped(t: np.ndarray, params: OscillatorParams) -> np.ndarray:
    """Solusi analitik untuk kasus unforced underdamped (b^2 < 4mk)."""
    m, k, b, x0, v0 = params.m, params.k, params.b, params.x0, params.v0
    gamma = b / (2.0 * m)
    disc = k / m - gamma ** 2
    if disc <= 0:
        raise ValueError("Sistem bukan underdamped; gunakan referensi numerik presisi tinggi.")
    omega_d = np.sqrt(disc)
    A = x0
    B = (v0 + gamma * x0) / omega_d
    env = np.exp(-gamma * t)
    return env * (A * np.cos(omega_d * t) + B * np.sin(omega_d * t))


def mechanical_energy(x: np.ndarray, v: np.ndarray, params: OscillatorParams) -> np.ndarray:
    return 0.5 * params.m * (v ** 2) + 0.5 * params.k * (x ** 2) + 0.25 * params.beta_cubic * (x ** 4)