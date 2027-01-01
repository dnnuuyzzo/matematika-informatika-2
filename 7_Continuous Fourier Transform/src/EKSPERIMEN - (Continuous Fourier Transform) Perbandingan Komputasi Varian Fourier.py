"""
Eksperimen Perbandingan Komputasi Varian Transformasi Fourier pada Sinyal 1D.

Skrip ini membandingkan performa komputasi (waktu eksekusi, puncak alokasi memori,
kompleksitas asimtotik, dan akurasi rekonstruksi MSE) tujuh varian Transformasi
Fourier pada sinyal 1D sintetis untuk ukuran data N in {64, 128, 256, 512, 1024}:
1. CFT  (Continuous Fourier Transform)  : Kuadratur numerik O(N^2) pada grid kontinu.
2. DFT  (Discrete Fourier Transform)    : Penjumlahan langsung O(N^2).
3. FFT  (Fast Fourier Transform)        : Cooley-Tukey Radix-2 O(N log N).
4. STFT (Short-Time Fourier Transform)  : Analisis jendela Hann tumpang tindih (overlap-add).
5. FrFT (Fractional Fourier Transform)  : Transformasi fraksional orde alpha=0.5 (basis eigen DFT).
6. NUFT (Non-Uniform Fourier Transform) : Transformasi sampel 1D tidak seragam (relevan pula
                                          pada domain sampling ireguler seperti astronomi/MRI).
7. SFT  (Sparse Fourier Transform)      : Estimasi spektrum jarang (K << N komponen dominan).

RUMUS MATEMATIS:
1. CFT : F(xi) = integral f(t) * exp(-i * 2 * pi * xi * t) dt
2. DFT : X[k]  = sum_{n=0}^{N-1} x[n] * exp(-i * 2 * pi * k * n / N)
3. FFT : X[k]  = E[k] + exp(-i * 2 * pi * k / N) * O[k]   (Cooley-Tukey Radix-2)
4. STFT: S(m, k) = sum_n x[n] * w[n - m*H] * exp(-i * 2 * pi * k * n / L)
5. FrFT: F^alpha = V * diag(lambda_k^alpha) * V^T          (dekomposisi eigen ortonormal DFT)
6. NUFT: X[k]  = sum_{n=0}^{N-1} x[n] * exp(-i * 2 * pi * k * t_n)   (t_n tidak seragam)
7. SFT : Estimasi langsung himpunan dukungan S (|S| = K << N) dan koefisien X[k], k in S.
"""

from __future__ import annotations

import csv
import math
import time
import tracemalloc
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"

OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# GENERATOR SINYAL UJI 1D SINTETIS
# ==============================================================================
def make_multitone_signal(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Membuat sinyal 1D K-sparse (4 nada murni) terperiodisasi rapi pada [0, 1)."""
    t = np.arange(n, dtype=float) / n
    x = (
        1.0 * np.cos(2.0 * np.pi * 3.0 * t)
        + 0.7 * np.sin(2.0 * np.pi * 7.0 * t)
        + 0.45 * np.cos(2.0 * np.pi * 13.0 * t)
        - 0.3 * np.sin(2.0 * np.pi * 21.0 * t)
    )
    return t, x


def make_localized_continuous_signal(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Membuat sinyal kontinu terlokalisasi untuk benchmark CFT & ICFT."""
    t = np.linspace(-4.0, 4.0, n)
    x = np.exp(-1.5 * t * t) * np.cos(2.0 * np.pi * 2.0 * t)
    return t, x


# ==============================================================================
# IMPLEMENTASI 7 VARIAN TRANSFORMASI FOURIER (1D)
# ==============================================================================
def variant_cft_roundtrip(t: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Varian 1: CFT & ICFT numerik berbasis kuadratur Trapesium komposit O(N^2)."""
    n = len(t)
    dt = float(t[1] - t[0])
    xi = np.linspace(-5.0, 5.0, n)
    dxi = float(xi[1] - xi[0])

    # Bobot Trapesium untuk domain waktu dan frekuensi
    w_t = np.ones(n)
    w_t[0] = 0.5
    w_t[-1] = 0.5
    w_xi = np.ones(n)
    w_xi[0] = 0.5
    w_xi[-1] = 0.5

    # F(xi) = integral f(t) exp(-i 2 pi xi t) dt
    kernel_fwd = np.exp(-2j * np.pi * np.outer(xi, t))
    f_hat = (kernel_fwd @ (w_t * x)) * dt

    # f(t) = integral F(xi) exp(+i 2 pi xi t) dxi
    kernel_inv = np.exp(2j * np.pi * np.outer(t, xi))
    x_rec = np.real((kernel_inv @ (w_xi * f_hat)) * dxi)
    return f_hat, x_rec


def variant_dft_roundtrip(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Varian 2: DFT & IDFT matriks langsung O(N^2)."""
    n = len(x)
    idx = np.arange(n)
    k_grid = idx[:, None]
    n_grid = idx[None, :]
    w_fwd = np.exp(-2j * np.pi * (k_grid * n_grid) / n)
    spec = w_fwd @ x
    x_rec = np.real((np.conjugate(w_fwd) @ spec) / n)
    return spec, x_rec


def _fft_radix2_iter(x: np.ndarray, inverse: bool = False) -> np.ndarray:
    """
    Cooley-Tukey Radix-2 FFT iteratif mandiri O(N log N) berbasis butterfly terstruktur
    (tanpa memanggil np.fft; N harus berupa pangkat 2).
    """
    n = len(x)
    # Permutasi bit-reversal secara vektorisasi indeks
    bits = int(math.log2(n))
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    arr = np.array(x, dtype=np.complex128)[rev]

    sign = 1.0 if inverse else -1.0
    length = 2
    while length <= n:
        half = length // 2
        angles = sign * 2.0 * np.pi * np.arange(half) / length
        twiddles = np.exp(1j * angles)
        blocks = arr.reshape(-1, length)
        u = blocks[:, :half].copy()
        v = blocks[:, half:] * twiddles[None, :]
        blocks[:, :half] = u + v
        blocks[:, half:] = u - v
        length <<= 1

    if inverse:
        arr /= n
    return arr


def variant_fft_roundtrip(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Varian 3: Cooley-Tukey Radix-2 FFT & IFFT mandiri O(N log N)."""
    spec = _fft_radix2_iter(x, inverse=False)
    x_rec = np.real(_fft_radix2_iter(spec, inverse=True))
    return spec, x_rec


def variant_stft_roundtrip(x: np.ndarray, win_len: int = 32, hop: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Varian 4: STFT & ISTFT berbasis jendela Hann dengan rekonstruksi overlap-add."""
    n = len(x)
    win_len = min(win_len, n)
    hop = max(1, win_len // 2)
    window = np.hanning(win_len)

    # Padding agar setiap sampel di tepi tercakup penuh oleh jendela tumpang tindih
    pad = win_len
    x_pad = np.pad(x, (pad, pad), mode="wrap")
    n_pad = len(x_pad)
    frames = []
    starts = list(range(0, n_pad - win_len + 1, hop))
    for s in starts:
        seg = x_pad[s : s + win_len] * window
        frames.append(_fft_radix2_iter(seg, inverse=False))
    stft_mat = np.array(frames)

    # Invers STFT (Overlap-Add dengan normalisasi jumlah kuadrat jendela)
    rec_pad = np.zeros(n_pad, dtype=float)
    norm_pad = np.zeros(n_pad, dtype=float)
    for idx_f, s in enumerate(starts):
        seg_rec = np.real(_fft_radix2_iter(stft_mat[idx_f], inverse=True)) * window
        rec_pad[s : s + win_len] += seg_rec
        norm_pad[s : s + win_len] += window * window

    valid = norm_pad > 1e-12
    rec_pad[valid] /= norm_pad[valid]
    x_rec = rec_pad[pad : pad + n]
    return stft_mat, x_rec


def _frft_kernel_matrix(n: int, alpha: float) -> np.ndarray:
    """
    Membangun matriks operator FrFT diskrit uniter orde alpha via matriks
    tridiagonal komutatif S (metode Candan-Kutay-Ozaktas).
    """
    k = np.arange(n)
    main_diag = 2.0 * np.cos(2.0 * np.pi * k / n)
    off_diag = np.ones(n - 1)
    s_mat = np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
    s_mat[0, -1] = 1.0
    s_mat[-1, 0] = 1.0

    # Vektor eigen ortonormal S juga merupakan vektor eigen DFT terpusat
    _, evecs = np.linalg.eigh(s_mat)
    # Penugasan nilai eigen DFT orde-k standar (siklus 1, -i, -1, i)
    dft_orders = np.arange(n) % 4
    eig_phase = np.exp(-1j * (np.pi / 2.0) * alpha * dft_orders)
    return (evecs * eig_phase[None, :]) @ evecs.T


def variant_frft_roundtrip(x: np.ndarray, alpha: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Varian 5: Fractional Fourier Transform orde alpha=0.5 dan inversnya (-alpha)."""
    n = len(x)
    f_alpha = _frft_kernel_matrix(n, alpha)
    spec = f_alpha @ x
    x_rec = np.real(np.conjugate(f_alpha.T) @ spec)
    return spec, x_rec


def variant_nuft_roundtrip(x: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    Varian 6: Non-Uniform Fourier Transform 1D pada simpul waktu tidak seragam.
    Merekonstruksi sinyal via penyelesaian sistem normal terregulasi ringan.
    """
    n = len(x)
    # Simpul waktu tidak seragam t_n = (n + jitter) / N
    jitter = rng.uniform(-0.22, 0.22, size=n)
    t_nu = (np.arange(n, dtype=float) + jitter) / n
    freqs = np.arange(-(n // 2), n - (n // 2), dtype=float)

    # Matriks NUFT: A[k, n] = exp(-i * 2 * pi * freq_k * t_n)
    a_mat = np.exp(-2j * np.pi * np.outer(freqs, t_nu))
    spec = a_mat @ x

    # Rekonstruksi x dari spektrum NUFT melalui kuadrat terkecil (normal equation)
    gram = np.conjugate(a_mat.T) @ a_mat + 1e-10 * np.eye(n)
    rhs = np.conjugate(a_mat.T) @ spec
    x_rec = np.real(np.linalg.solve(gram, rhs))
    return spec, x_rec


def variant_sft_roundtrip(x: np.ndarray, top_k: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """
    Varian 7: Sparse Fourier Transform (SFT) untuk sinyal jarang di frekuensi (K << N).
    Menggunakan subsampling bucket berstriding dua tahap untuk melokalisasi K frekuensi
    dominan secara hemat memori O(B + K) dan cepat tanpa mengevaluasi seluruh N bin.
    """
    n = len(x)
    b_size = min(n, max(64, n // 4))
    stride = max(1, n // b_size)

    # Tahap 1: Lokalisasi bucket aktif via Radix-2 FFT mini berukuran B << N
    bucket_spec = _fft_radix2_iter(x[::stride], inverse=False)
    active_buckets = np.argsort(np.abs(bucket_spec))[-top_k:]

    # Tahap 2: Evaluasi langsung kandidat frekuensi hanya di dalam bucket aktif (hemat memori)
    n_idx = np.arange(n, dtype=float)
    candidates: List[int] = []
    for b in active_buckets:
        for alias in range(stride):
            k_cand = int(b + alias * b_size)
            if k_cand < n:
                candidates.append(k_cand)

    est_vals = np.empty(len(candidates), dtype=np.complex128)
    for i_c, k_c in enumerate(candidates):
        est_vals[i_c] = np.dot(x, np.exp(-2j * np.pi * k_c * n_idx / n))

    # Ambil top_k komponen dominan dan rekonstruksi hanya dari K suku non-nol
    keep_idx = np.argsort(np.abs(est_vals))[-top_k:]
    sparse_spec = np.zeros(n, dtype=np.complex128)
    x_rec_c = np.zeros(n, dtype=np.complex128)
    for idx_sel in keep_idx:
        k_val = candidates[int(idx_sel)]
        c_val = est_vals[int(idx_sel)]
        sparse_spec[k_val] = c_val
        x_rec_c += c_val * np.exp(2j * np.pi * k_val * n_idx / n)

    return sparse_spec, np.real(x_rec_c / n)


# ==============================================================================
# PENGUKURAN WAKTU, MEMORI, DAN AKURASI MSE
# ==============================================================================
def measure_variant(fn: Callable[[], Tuple[np.ndarray, np.ndarray]], x_ref: np.ndarray) -> Dict[str, float]:
    """Mengukur waktu eksekusi (ms), puncak memori (KB), dan MSE rekonstruksi."""
    tracemalloc.start()
    t0 = time.perf_counter()
    _, x_rec = fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    mse = float(np.mean((x_ref - x_rec) ** 2))
    return {
        "time_ms": elapsed_ms,
        "peak_mem_kb": peak_bytes / 1024.0,
        "mse": mse,
    }


def main() -> None:
    """Menjalankan benchmark komputasi 7 varian Transformasi Fourier pada sinyal 1D."""
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 9.0,
            "grid.alpha": 0.32,
            "grid.linestyle": "--",
        }
    )

    sizes = [64, 128, 256, 512, 1024]
    variants = ["CFT", "DFT", "FFT", "STFT", "FrFT", "NUFT", "SFT"]
    complexities = {
        "CFT": "O(N^2)",
        "DFT": "O(N^2)",
        "FFT": "O(N log N)",
        "STFT": "O(N * L log L)",
        "FrFT": "O(N^2)",
        "NUFT": "O(N^2)",
        "SFT": "O(K * N / B + B log B)",
    }
    domain_notes = {
        "CFT": "Sinyal kontinu analitik & filter analog",
        "DFT": "Referensi diskrit langsung ukuran kecil",
        "FFT": "Pemrosesan sinyal digital skala besar & real-time",
        "STFT": "Sinyal non-stasioner (audio, bicara, chirp)",
        "FrFT": "Domain waktu-frekuensi terotasi & optika",
        "NUFT": "Sampling 1D/multidimensi tidak seragam (astronomi/MRI)",
        "SFT": "Sinyal jarang (sparse) pada telekomunikasi & compressed sensing",
    }

    rng = np.random.default_rng(42)
    rows: List[Dict[str, object]] = []
    results_by_var: Dict[str, Dict[str, List[float]]] = {
        v: {"time_ms": [], "peak_mem_kb": [], "mse": []} for v in variants
    }

    print("=" * 98)
    print("PERBANDINGAN KOMPUTASI 7 VARIAN TRANSFORMASI FOURIER (SINYAL 1D)")
    print("=" * 98)
    print(f"{'N':>5} | {'Varian':<6} | {'Kompleksitas':<22} | {'Waktu (ms)':>11} | {'Memori (KB)':>12} | {'MSE Rekonst.':>13}")
    print("-" * 98)

    for n in sizes:
        _, x_tone = make_multitone_signal(n)
        t_cont, x_cont = make_localized_continuous_signal(n)

        runners: Dict[str, Tuple[Callable[[], Tuple[np.ndarray, np.ndarray]], np.ndarray]] = {
            "CFT": (lambda tc=t_cont, xc=x_cont: variant_cft_roundtrip(tc, xc), x_cont),
            "DFT": (lambda xt=x_tone: variant_dft_roundtrip(xt), x_tone),
            "FFT": (lambda xt=x_tone: variant_fft_roundtrip(xt), x_tone),
            "STFT": (lambda xt=x_tone: variant_stft_roundtrip(xt), x_tone),
            "FrFT": (lambda xt=x_tone: variant_frft_roundtrip(xt, alpha=0.5), x_tone),
            "NUFT": (lambda xt=x_tone: variant_nuft_roundtrip(xt, rng), x_tone),
            "SFT": (lambda xt=x_tone: variant_sft_roundtrip(xt, top_k=8), x_tone),
        }

        for v in variants:
            fn, ref = runners[v]
            stats = measure_variant(fn, ref)
            results_by_var[v]["time_ms"].append(stats["time_ms"])
            results_by_var[v]["peak_mem_kb"].append(stats["peak_mem_kb"])
            results_by_var[v]["mse"].append(stats["mse"])

            print(
                f"{n:>5} | {v:<6} | {complexities[v]:<22} | {stats['time_ms']:>11.3f} | "
                f"{stats['peak_mem_kb']:>12.2f} | {stats['mse']:>13.3e}"
            )
            rows.append(
                {
                    "ukuran_N": n,
                    "varian": v,
                    "kompleksitas_teoritis": complexities[v],
                    "waktu_eksekusi_ms": stats["time_ms"],
                    "puncak_memori_kb": stats["peak_mem_kb"],
                    "mse_rekonstruksi": stats["mse"],
                    "karakteristik_domain": domain_notes[v],
                }
            )

    # Simpan laporan CSV ke outputs/
    csv_path = OUT_DIR / "LAPORAN - (Continuous Fourier Transform) Perbandingan Komputasi Varian Fourier.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    palette = {
        "CFT": "#1f78b4",
        "DFT": "#e31a1c",
        "FFT": "#33a02c",
        "STFT": "#ff7f00",
        "FrFT": "#6a3d9a",
        "NUFT": "#b15928",
        "SFT": "#17becf",
    }
    markers = {"CFT": "o", "DFT": "s", "FFT": "^", "STFT": "D", "FrFT": "v", "NUFT": "P", "SFT": "*"}

    # Grafik 1: Waktu Eksekusi vs Ukuran Data N (skala log)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for v in variants:
        ax.plot(
            sizes,
            results_by_var[v]["time_ms"],
            marker=markers[v],
            color=palette[v],
            linewidth=2.0,
            markersize=6.5,
            label=f"{v} ({complexities[v]})",
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_title("Perbandingan Waktu Eksekusi 7 Varian Transformasi Fourier (Sinyal 1D)")
    ax.set_xlabel("Ukuran Sinyal $N$ (jumlah sampel)")
    ax.set_ylabel("Waktu Eksekusi (milidetik, skala log)")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Waktu Eksekusi Varian Fourier.png", dpi=200)
    plt.close(fig)

    # Grafik 2: Penggunaan Memori Puncak per Varian pada N = 512 dan N = 1024
    x_pos = np.arange(len(variants))
    width = 0.36
    mem_512 = [results_by_var[v]["peak_mem_kb"][3] for v in variants]
    mem_1024 = [results_by_var[v]["peak_mem_kb"][4] for v in variants]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(x_pos - width / 2, mem_512, width, color="#6baed6", edgecolor="#222222", label="$N = 512$")
    b2 = ax.bar(x_pos + width / 2, mem_1024, width, color="#1f4e79", edgecolor="#222222", label="$N = 1024$")
    ax.set_yscale("log")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h * 1.18, f"{h:.0f} KB", ha="center", va="bottom", fontsize=8.2)

    ax.set_title("Perbandingan Puncak Alokasi Memori 7 Varian Transformasi Fourier (Skala Log)")
    ax.set_xlabel("Varian Transformasi Fourier")
    ax.set_ylabel("Puncak Alokasi Memori (KB, skala log)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(variants)
    ax.set_ylim(1.0, max(mem_1024) * 4.5)
    ax.grid(True, axis="y", which="both")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Penggunaan Memori Varian Fourier.png", dpi=200)
    plt.close(fig)

    # Grafik 3: Akurasi Rekonstruksi MSE pada N = 512 (skala log)
    mse_512 = [max(results_by_var[v]["mse"][3], 1e-32) for v in variants]
    bar_colors = [palette[v] for v in variants]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars = ax.bar(x_pos, mse_512, width=0.56, color=bar_colors, edgecolor="#222222")
    ax.set_yscale("log")
    for bar, val in zip(bars, mse_512):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 2.2,
            f"{val:.1e}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_title("Perbandingan Galat Rekonstruksi MSE 7 Varian Transformasi Fourier ($N = 512$)")
    ax.set_xlabel("Varian Transformasi Fourier")
    ax.set_ylabel("Mean Squared Error (MSE, skala log)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(variants)
    ax.set_ylim(min(mse_512) * 0.1, max(mse_512) * 50.0)
    ax.grid(True, axis="y", which="both")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Continuous Fourier Transform) Galat Rekonstruksi MSE Varian Fourier.png", dpi=200)
    plt.close(fig)

    print("-" * 98)
    print(f"Laporan CSV tersimpan: {csv_path.name}")
    print("=" * 98)


if __name__ == "__main__":
    main()
