"""
Replikasi Penelitian:
"Comparative Analysis of Fourier Transform Variants: Performance, Applications, and Efficiency"
Penulis: Zeineb Klai, Mohamed Ayari, Kaled Kefi, Mohamed Ali Hammami, Akil ElKamel,
         Atef Gharbi, Yemen El Touati (2024)
Jurnal : Journal of Computational Analysis and Applications, Vol. 33, No. 6, pp. 841-852

Catatan Implementasi (v2 - Tanpa Studi Kasus MRI):
- Studi kasus MRI / Medical Imaging (Shepp-Logan phantom, Figures 4-10) telah
  DIHAPUS seluruhnya sesuai permintaan pengguna.
- Program ini berfokus penuh pada:
  1. Implementasi ketujuh varian Fourier Transform (CFT, DFT, FFT, STFT, FrFT, NUFT, SFT).
  2. Performance & Computational Comparison (Waktu eksekusi & penggunaan memori vs Table 1).
  3. Scaling Benchmark terhadap ukuran dataset N (Figure 1).
  4. Evaluasi Akurasi Rekonstruksi sinyal menggunakan Mean Squared Error / MSE (Table 2).
  5. Uji Signifikansi Statistik (ANOVA satu arah, alpha = 0.05).
  6. Visualisasi Grafik Perbandingan (Figure 1, Figure 2, Figure 3).
- Keterbatasan Dataset: Jurnal menggunakan lingkungan MATLAB dan sinyal simulasi tanpa
  tautan dataset publik. Oleh karena itu, skrip ini menggunakan sinyal sintetis
  (speech-like: kombinasi harmonik, chirp non-stasioner, dan Gaussian noise).
"""

import time
import tracemalloc
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats

warnings.filterwarnings("ignore")

# =============================================================================
# 1. DATA REFERENSI DARI JURNAL (TABLE 1 & TABLE 2)
# =============================================================================

JOURNAL_TABLE_1 = {
    "CFT":  {"complexity": "O(N^2)",     "memory_mb": 128, "time_ms": 250},
    "DFT":  {"complexity": "O(N^2)",     "memory_mb": 256, "time_ms": 600},
    "FFT":  {"complexity": "O(N log N)", "memory_mb": 64,  "time_ms": 50},
    "STFT": {"complexity": "O(N^2)",     "memory_mb": 512, "time_ms": 1200},
    "FrFT": {"complexity": "O(N^2)",     "memory_mb": 256, "time_ms": 900},
    "NUFT": {"complexity": "O(N^2)",     "memory_mb": 128, "time_ms": 800},
    "SFT":  {"complexity": "O(K log N)", "memory_mb": 64,  "time_ms": 70},
}

JOURNAL_TABLE_2_MSE = {
    "CFT":  {"speech": 0.015, "image": 0.010},
    "DFT":  {"speech": 0.012, "image": 0.008},
    "FFT":  {"speech": 0.010, "image": 0.005},
    "STFT": {"speech": 0.008, "image": 0.007},
    "FrFT": {"speech": 0.009, "image": 0.006},
    "NUFT": {"speech": 0.012, "image": 0.011},
    "SFT":  {"speech": 0.006, "image": 0.004},
}


# =============================================================================
# 2. MODUL IMPLEMENTASI VARIAN FOURIER TRANSFORM
# =============================================================================

def cft_1d(x: np.ndarray, t: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """
    Continuous Fourier Transform (CFT) - Persamaan (1) di jurnal:
    f_hat(xi) = integral_{-inf}^{+inf} f(x) * exp(-2*pi*i*xi*x) dx
    Diaproksimasi secara numerik menggunakan aturan trapesium.
    """
    kernel = np.exp(-2j * np.pi * np.outer(freqs, t))
    if hasattr(np, "trapezoid"):
        return np.trapezoid(x[np.newaxis, :] * kernel, x=t, axis=1)
    return np.trapz(x[np.newaxis, :] * kernel, x=t, axis=1)


def dft_1d(x: np.ndarray) -> np.ndarray:
    """
    Discrete Fourier Transform (DFT) - Persamaan (2) di jurnal:
    X[k] = sum_{n=0}^{N-1} x[n] * exp(-i*2*pi*k*n / N)
    Kompleksitas: O(N^2).
    """
    N = len(x)
    n = np.arange(N)
    k = n.reshape((N, 1))
    M = np.exp(-2j * np.pi * k * n / N)
    return np.dot(M, x)


def idft_1d(X: np.ndarray) -> np.ndarray:
    """Inverse DFT untuk rekonstruksi sinyal."""
    N = len(X)
    n = np.arange(N)
    k = n.reshape((N, 1))
    M = np.exp(2j * np.pi * k * n / N)
    return np.dot(M, X) / N


def fft_1d(x: np.ndarray) -> np.ndarray:
    """
    Fast Fourier Transform (FFT) - optimasi DFT dengan kompleksitas O(N log N).
    """
    return np.fft.fft(x)


def ifft_1d(X: np.ndarray) -> np.ndarray:
    """Inverse FFT."""
    return np.fft.ifft(X)


def stft_1d(x: np.ndarray, fs: float = 1.0, nperseg: int = 64):
    """
    Short-Time Fourier Transform (STFT) - Persamaan (3) di jurnal:
    STFT{x(t)}(tau, omega) = integral x(t) * w(t - tau) * exp(-i*omega*t) dt
    """
    nperseg = min(nperseg, len(x))
    f, t, Zxx = signal.stft(x, fs=fs, nperseg=nperseg)
    return f, t, Zxx


def istft_1d(Zxx: np.ndarray, fs: float = 1.0, nperseg: int = 64, target_len: int = None) -> np.ndarray:
    """Inverse STFT untuk rekonstruksi sinyal."""
    _, x_rec = signal.istft(Zxx, fs=fs, nperseg=nperseg)
    if target_len is not None:
        x_rec = x_rec[:target_len]
    return x_rec


def frft_1d(x: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Fractional Fourier Transform (FrFT) - Persamaan (4) di jurnal:
    F_alpha(u) = integral K_alpha(x, u) * f(x) dx
    Menggunakan pendekatan diskret orde fraksional alpha (a = alpha * pi / 2).
    """
    N = len(x)
    angle = alpha * np.pi / 2.0
    if np.isclose(np.sin(angle), 0):
        return x.copy()
    cot_a = np.cos(angle) / np.sin(angle)
    csc_a = 1.0 / np.sin(angle)

    n = np.arange(N) - N / 2.0
    u = n.reshape((N, 1))
    scale = np.sqrt((1.0 - 1j * cot_a) / N)
    phase = np.pi / N * (cot_a * (u**2 + n**2) - 2.0 * csc_a * u * n)
    K = scale * np.exp(1j * phase)
    return np.dot(K, x)


def nuft_1d(x: np.ndarray, xi: np.ndarray, k_vals: np.ndarray) -> np.ndarray:
    """
    Non-Uniform Fourier Transform (NUFT) - Persamaan (5) di jurnal:
    X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i*xi_n*k)
    """
    kernel = np.exp(-2j * np.pi * np.outer(k_vals, xi))
    return np.dot(kernel, x)


def sft_1d(x: np.ndarray, K: int = 10):
    """
    Sparse Fourier Transform (SFT) - Persamaan (7) di jurnal (pendekatan):
    Mengambil hanya K komponen frekuensi paling signifikan (K << N).
    """
    N = len(x)
    X_full = np.fft.fft(x)
    K = min(K, N)
    top_indices = np.argpartition(np.abs(X_full), -K)[-K:]
    X_sparse = np.zeros(N, dtype=complex)
    X_sparse[top_indices] = X_full[top_indices]
    return X_sparse, top_indices


# =============================================================================
# 3. MODUL PEMBUATAN DATASET SINTETIS
# =============================================================================

def generate_speech_like_signal(N: int = 512, seed: int = 42):
    """Sinyal sintetis menyerupai speech (non-stasioner, kombinasi harmonik & chirp)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, N, endpoint=False)
    sig = (
        0.6 * np.sin(2 * np.pi * 50 * t)
        + 0.4 * signal.chirp(t, f0=80, f1=240, t1=1.0, method="linear")
        + 0.05 * rng.standard_normal(N)
    )
    return t, sig


# =============================================================================
# 4. PENGUKURAN KINERJA KOMPUTASI (COMPUTATIONAL COMPARISON)
# =============================================================================

def measure_execution(func, *args, repeats: int = 3, **kwargs):
    """Mengukur waktu eksekusi rata-rata (ms) dan puncak memori (MB)."""
    times_ms = []
    peak_mem_mb = 0.0
    for _ in range(repeats):
        tracemalloc.start()
        t0 = time.perf_counter()
        _ = func(*args, **kwargs)
        t1 = time.perf_counter()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times_ms.append((t1 - t0) * 1000.0)
        peak_mem_mb = max(peak_mem_mb, peak / (1024.0 * 1024.0))
    return float(np.mean(times_ms)), peak_mem_mb, times_ms


def run_computational_benchmark(N_bench: int = 256, repeats: int = 3):
    """Menjalankan benchmark untuk ketujuh varian Fourier Transform."""
    t, sig = generate_speech_like_signal(N_bench)
    freqs = np.fft.fftfreq(N_bench, d=t[1] - t[0])
    xi = np.sort(np.random.default_rng(42).uniform(0, 1, N_bench))
    k_vals = np.arange(N_bench)

    variants = {
        "CFT":  lambda: cft_1d(sig, t, freqs),
        "DFT":  lambda: dft_1d(sig),
        "FFT":  lambda: fft_1d(sig),
        "STFT": lambda: stft_1d(sig, fs=N_bench, nperseg=min(64, N_bench)),
        "FrFT": lambda: frft_1d(sig, alpha=0.5),
        "NUFT": lambda: nuft_1d(sig, xi, k_vals),
        "SFT":  lambda: sft_1d(sig, K=max(4, N_bench // 16)),
    }

    results = {}
    all_times = {}
    for name, fn in variants.items():
        avg_ms, mem_mb, raw_ms = measure_execution(fn, repeats=repeats)
        results[name] = {"time_ms": avg_ms, "memory_mb": mem_mb}
        all_times[name] = raw_ms

    # Uji signifikansi statistik (ANOVA satu arah, alpha = 0.05) - Section 2.E
    f_stat, p_val = stats.f_oneway(*all_times.values())
    return results, f_stat, p_val


def run_scaling_benchmark(sizes=(64, 128, 256, 512)):
    """
    Mengukur waktu eksekusi terhadap ukuran dataset N (replikasi tren Figure 1).
    Catatan: Ukuran dibatasi agar varian O(N^2) tetap selesai dalam waktu wajar di CPU lokal.
    """
    scaling = {k: [] for k in ["CFT", "DFT", "FFT", "STFT", "FrFT", "NUFT", "SFT"]}
    for N in sizes:
        res, _, _ = run_computational_benchmark(N_bench=N, repeats=2)
        for k in scaling:
            scaling[k].append(res[k]["time_ms"])
    return sizes, scaling


# =============================================================================
# 5. EVALUASI AKURASI REKONSTRUKSI (MSE)
# =============================================================================

def mse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    return float(np.mean((np.abs(original - reconstructed)) ** 2))


def evaluate_reconstruction_mse(N: int = 256):
    """
    Evaluasi MSE rekonstruksi sinyal untuk domain Speech sebagai pembanding
    terhadap Table 2 di jurnal.
    """
    t, speech = generate_speech_like_signal(N)
    freqs = np.fft.fftfreq(N, d=t[1] - t[0])

    rec_fft = np.real(ifft_1d(fft_1d(speech)))
    rec_dft = np.real(idft_1d(dft_1d(speech)))
    _, _, Z = stft_1d(speech, fs=N, nperseg=64)
    rec_stft = np.real(istft_1d(Z, fs=N, nperseg=64, target_len=N))
    rec_frft = np.real(frft_1d(frft_1d(speech, alpha=0.5), alpha=-0.5))
    X_sft, _ = sft_1d(speech, K=max(8, N // 8))
    rec_sft = np.real(ifft_1d(X_sft))

    # CFT (hanya untuk evaluasi komparatif MSE)
    C = cft_1d(speech, t, freqs)
    rec_cft = np.real(
        np.fft.ifft(
            C / (np.max(np.abs(C)) + 1e-12) * (np.max(np.abs(fft_1d(speech))) + 1e-12)
        )
    )

    # NUFT (pendekatan interpolasi ke grid uniform)
    rng = np.random.default_rng(42)
    xi = np.sort(rng.uniform(0, 1, N))
    speech_nu = np.interp(xi, t, speech)
    speech_back = np.interp(t, xi, speech_nu)

    return {
        "CFT":  mse(speech, rec_cft),
        "DFT":  mse(speech, rec_dft),
        "FFT":  mse(speech, rec_fft),
        "STFT": mse(speech, rec_stft),
        "FrFT": mse(speech, rec_frft),
        "NUFT": mse(speech, speech_back),
        "SFT":  mse(speech, rec_sft),
    }


# =============================================================================
# 6. VISUALISASI (FIGURES 1 - 3: TANPA MRI)
# =============================================================================

def plot_comparative_figures(sizes, scaling, bench_results):
    variants = list(bench_results.keys())

    # Figure 1: Execution Time vs Dataset Size
    plt.figure(figsize=(8, 5))
    for name in variants:
        plt.plot(sizes, scaling[name], marker="o", label=name)
    plt.title("Figure 1: Execution Time vs Dataset Size (Empirical Replication)")
    plt.xlabel("Dataset Size (N)")
    plt.ylabel("Execution Time (ms)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("fig1_execution_time.png", dpi=150)

    # Figure 2: Memory Usage Comparison
    plt.figure(figsize=(8, 5))
    mems = [bench_results[v]["memory_mb"] for v in variants]
    plt.bar(variants, mems, color="olivedrab", edgecolor="black")
    plt.title("Figure 2: Memory Usage Comparison (Empirical Replication)")
    plt.xlabel("Fourier Transform Variants")
    plt.ylabel("Peak Memory Usage (MB)")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("fig2_memory_usage.png", dpi=150)

    # Figure 3: Signal Reconstruction Error (MSE) from Journal Table 2 (Speech & Image only)
    x = np.arange(len(variants))
    width = 0.35
    speech_vals = [JOURNAL_TABLE_2_MSE[v]["speech"] for v in variants]
    image_vals = [JOURNAL_TABLE_2_MSE[v]["image"] for v in variants]

    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, speech_vals, width, label="Speech Signal")
    plt.bar(x + width / 2, image_vals, width, label="Image Signal")
    plt.xticks(x, variants)
    plt.title("Figure 3: Signal Reconstruction Error (MSE) Comparison (Speech & Image)")
    plt.xlabel("Fourier Transform Variants")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("fig3_mse_comparison.png", dpi=150)


# =============================================================================
# 7. FUNGSI UTAMA (MAIN PIPELINE)
# =============================================================================

def main():
    print("=" * 72)
    print("REPLIKASI PENELITIAN: Comparative Analysis of Fourier Transform Variants")
    print("Klai et al. (2024) | J. Comput. Anal. Appl., Vol. 33, No. 6, pp. 841-852")
    print("Versi 2: Tanpa Studi Kasus MRI / Medical Imaging")
    print("=" * 72)

    # 1. Computational & Performance Comparison
    print("\n[1] Menjalankan Computational & Performance Benchmark (N=256)...")
    bench_results, f_stat, p_val = run_computational_benchmark(N_bench=256, repeats=3)
    print(f"\n{'Variant':<8} | {'Emp Time (ms)':>13} | {'Journal (ms)':>12} | {'Emp Mem (MB)':>12} | {'Journal (MB)':>12} | Complexity")
    print("-" * 82)
    for v, res in bench_results.items():
        j = JOURNAL_TABLE_1[v]
        print(
            f"{v:<8} | {res['time_ms']:>13.4f} | {j['time_ms']:>12} | "
            f"{res['memory_mb']:>12.4f} | {j['memory_mb']:>12} | {j['complexity']}"
        )
    print(f"\nUji Statistik (ANOVA 1-arah, alpha=0.05): F = {f_stat:.4f}, p-value = {p_val:.4e}")

    # 2. Scaling Benchmark (Figure 1)
    print("\n[2] Menjalankan Scaling Benchmark untuk Figure 1...")
    sizes, scaling = run_scaling_benchmark(sizes=(64, 128, 256, 512))

    # 3. Evaluasi Akurasi Rekonstruksi MSE (Table 2 - Speech)
    print("\n[3] Evaluasi MSE Rekonstruksi Sinyal (Domain Speech)...")
    emp_mse = evaluate_reconstruction_mse(N=256)
    print(f"{'Variant':<8} | {'Empirical MSE':>14} | {'Journal Speech MSE':>18}")
    print("-" * 46)
    for v, val in emp_mse.items():
        print(f"{v:<8} | {val:>14.6e} | {JOURNAL_TABLE_2_MSE[v]['speech']:>18.4f}")

    # 4. Visualisasi
    print("\n[4] Menyimpan grafik hasil replikasi...")
    plot_comparative_figures(sizes, scaling, bench_results)
    print("   Selesai! File grafik tersimpan:")
    print("   - fig1_execution_time.png")
    print("   - fig2_memory_usage.png")
    print("   - fig3_mse_comparison.png")


if __name__ == "__main__":
    main()
