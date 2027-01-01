import numpy as np


def make_multitone(n: int = 1024, fs: float = 1000.0, noise_std: float = 0.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    sig = (
        1.0 * np.sin(2 * np.pi * 50 * t)
        + 0.6 * np.cos(2 * np.pi * 120 * t)
        + 0.3 * np.sin(2 * np.pi * 260 * t)
    )
    if noise_std > 0:
        sig = sig + rng.normal(0.0, noise_std, size=n)
    return t, sig


def make_chirp(n: int = 1024, fs: float = 1000.0, f0: float = 20.0, f1: float = 350.0, noise_std: float = 0.05, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    k = (f1 - f0) / (t[-1] + 1e-9)
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2)
    sig = np.sin(phase)
    if noise_std > 0:
        sig = sig + rng.normal(0.0, noise_std, size=n)
    return t, sig


def make_sparse_harmonic(n: int = 1024, fs: float = 1000.0, n_tones: int = 3, noise_std: float = 0.01, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    freqs = rng.choice(np.arange(20, int(fs // 3), 15), size=n_tones, replace=False)
    sig = sum(np.cos(2 * np.pi * f * t) for f in freqs)
    if noise_std > 0:
        sig = sig + rng.normal(0.0, noise_std, size=n)
    return t, sig


def make_nonuniform_sample(n: int = 1024, fs: float = 1000.0, jitter_ratio: float = 0.25, seed: int = 42):
    rng = np.random.default_rng(seed)
    t_uniform = np.arange(n) / fs
    dt = 1.0 / fs
    jitter = rng.uniform(-jitter_ratio * dt, jitter_ratio * dt, size=n)
    t_nu = np.clip(t_uniform + jitter, t_uniform[0], t_uniform[-1])
    t_nu = np.sort(t_nu)
    y_true = np.sin(2 * np.pi * 65 * t_nu) + 0.5 * np.cos(2 * np.pi * 190 * t_nu)
    y_uniform_ref = np.sin(2 * np.pi * 65 * t_uniform) + 0.5 * np.cos(2 * np.pi * 190 * t_uniform)
    return t_uniform, t_nu, y_true, y_uniform_ref