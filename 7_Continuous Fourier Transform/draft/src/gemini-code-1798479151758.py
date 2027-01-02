import time
import tracemalloc
import numpy as np
from scipy.stats import ttest_rel


def benchmark_callable(fn, repeats: int = 5):
    times_ms = []
    peak_mem_mb = []
    out = None

    for _ in range(repeats):
        tracemalloc.start()
        t0 = time.perf_counter()
        out = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        times_ms.append(elapsed_ms)
        peak_mem_mb.append(peak / (1024 * 1024))

    return {
        "mean_ms": float(np.mean(times_ms)),
        "std_ms": float(np.std(times_ms)),
        "peak_mem_mb": float(np.mean(peak_mem_mb)),
        "raw_times_ms": times_ms,
        "output": out,
    }


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    n = min(len(y_true), len(y_pred))
    return float(np.mean((y_true[:n] - y_pred[:n]) ** 2))


def snr_db(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    n = min(len(y_true), len(y_pred))
    noise = y_true[:n] - y_pred[:n]
    denom = np.sum(noise**2) + 1e-12
    return float(10.0 * np.log10((np.sum(y_true[:n] ** 2) + 1e-12) / denom))


def paired_t_test(a: list[float], b: list[float]) -> float:
    _, p_val = ttest_rel(a, b)
    return float(p_val)


def paper_reference_table_non_mri() -> dict[str, dict[str, float | str]]:
    """
    Ringkasan angka yang dilaporkan jurnal (Tabel 1 & Tabel 2 non-MRI)
    sebagai konteks pembanding eksternal saja.
    """
    return {
        "DFT": {"complexity": "O(N^2)", "mem_mb": 256, "t_ms_1e4": 600, "mse_speech": 0.012, "mse_image": 0.008},
        "FFT": {"complexity": "O(N log N)", "mem_mb": 64, "t_ms_1e4": 50, "mse_speech": 0.010, "mse_image": 0.005},
        "STFT": {"complexity": "O(N^2)*", "mem_mb": 512, "t_ms_1e4": 1200, "mse_speech": 0.008, "mse_image": 0.007},
        "FrFT": {"complexity": "O(N^2)*", "mem_mb": 256, "t_ms_1e4": 900, "mse_speech": 0.009, "mse_image": 0.006},
        "NUFT": {"complexity": "O(N^2)*", "mem_mb": 128, "t_ms_1e4": 800, "mse_speech": 0.012, "mse_image": 0.011},
        "SFT": {"complexity": "O(K log N)", "mem_mb": 64, "t_ms_1e4": 70, "mse_speech": 0.006, "mse_image": 0.004},
    }