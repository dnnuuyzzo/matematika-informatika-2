from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SignalSpec:
    name: str
    f0: float
    duration: float
    fs: float
    values: np.ndarray
    time: np.ndarray


def _time_grid(duration: float, fs: float) -> np.ndarray:
    n_samples = int(round(duration * fs))
    return np.arange(n_samples, dtype=np.float64) / fs


def generate_dataset(
    fs: float = 60_000.0,
    duration: float = 0.002,
    f0: float = 1_000.0,
    seed: int = 42,
) -> dict[str, SignalSpec]:
    """Menghasilkan variasi sinyal periodik & non-stasioner untuk uji generalisasi."""
    rng = np.random.default_rng(seed)
    t = _time_grid(duration, fs)
    phase = (t * f0) % 1.0

    sawtooth = 2.0 * phase - 1.0
    square = np.where(phase < 0.5, 1.0, -1.0)
    triangle = 1.0 - 4.0 * np.abs(phase - 0.5)
    pulse_train = np.where(phase < 0.15, 1.0, -0.15)

    # Sinyal kompleks mirip vokal/harmonik + noise pita lebar
    complex_voice = (
        0.65 * np.sin(2 * np.pi * f0 * t)
        + 0.35 * np.sin(2 * np.pi * 2 * f0 * t + 0.4)
        + 0.20 * np.sin(2 * np.pi * 3 * f0 * t - 0.7)
        + 0.10 * np.sin(2 * np.pi * 7 * f0 * t + 1.1)
    )
    noisy_sawtooth = sawtooth + 0.25 * rng.standard_normal(len(t))

    # Chirp (frekuensi menyapu) untuk menguji asumsi periodisitas ketat
    f_end = min(f0 * 4.0, fs * 0.4)
    chirp = np.sin(2 * np.pi * (f0 * t + 0.5 * (f_end - f0) * (t**2) / duration))

    specs = {
        "sawtooth": sawtooth,
        "square": square,
        "triangle": triangle,
        "pulse_train": pulse_train,
        "complex_voice": complex_voice,
        "noisy_sawtooth": noisy_sawtooth,
        "chirp": chirp,
    }
    return {
        name: SignalSpec(name=name, f0=f0, duration=duration, fs=fs, values=val, time=t)
        for name, val in specs.items()
    }