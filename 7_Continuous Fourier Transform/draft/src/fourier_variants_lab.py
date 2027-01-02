"""
================================================================================
LABORATORIUM BELAJAR TRANSFORMASI FOURIER (DARI NOL / FROM SCRATCH)
================================================================================
Berdasarkan jurnal:
"Comparative Analysis of Fourier Transform Variants: Performance, Applications,
and Efficiency" — Zeineb Klai et al. (2024), Vol. 33, No. 6, pp. 841-852.

Catatan penting:
Program ini dirancang secara bertahap untuk membantu memahami teori, konsep
matematika, dan mekanisme internal dari 7 varian Fourier Transform yang dibahas
di dalam jurnal:
  1. CFT  (Continuous Fourier Transform) — simulasi numerik
  2. DFT  (Discrete Fourier Transform)   — dari nol O(N^2)
  3. FFT  (Fast Fourier Transform)       — Cooley-Tukey Radix-2 dari nol O(N log N)
  4. STFT (Short-Time Fourier Transform) — analisis waktu-frekuensi
  5. FrFT (Fractional Fourier Transform) — rotasi domain waktu-frekuensi
  6. NUFT (Non-Uniform Fourier Transform)— sampling tidak seragam (1D)
  7. SFT  (Sparse Fourier Transform)     — sinyal jarang (sparse) di frekuensi

Sesuai instruksi:
- TIDAK menggunakan studi kasus MRI sama sekali.
- Fokus pada: Performance Comparison, Computational Comparison, dan
  Graphical Comparison menggunakan sinyal sintetis 1D (audio/chirp/sparse).

Cara menjalankan:
  python fourier_variants_lab.py
"""

import math
import time
import tracemalloc
import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
# TAHAP 0: UTILITAS & PEMBUATAN SINYAL SEDERHANA
# ==============================================================================
def buat_sinyal_campuran(N=64, fs=64.0, freqs=(3.0, 7.0), amps=(1.0, 0.5)):
    """
    Membuat sinyal stasioner 1D dari penjumlahan gelombang sinus:
        x(t) = sum_i A_i * sin(2 * pi * f_i * t)
    """
    t = np.arange(N) / fs
    x = np.zeros(N, dtype=float)
    for f, a in zip(freqs, amps):
        x += a * np.sin(2 * math.pi * f * t)
    return t, x


def buat_sinyal_chirp(N=256, fs=256.0, f_start=5.0, f_end=60.0):
    """
    Membuat sinyal non-stasioner (chirp) yang frekuensinya berubah seiring waktu.
    Cocok untuk memahami mengapa STFT dan FrFT dibutuhkan.
    """
    t = np.arange(N) / fs
    T = N / fs
    k = (f_end - f_start) / T  # laju perubahan frekuensi
    phase = 2 * math.pi * (f_start * t + 0.5 * k * t**2)
    return t, np.sin(phase)


# ==============================================================================
# TAHAP 1: CONTINUOUS FOURIER TRANSFORM (CFT) — Aproksimasi Numerik
# ==============================================================================
# Teori (Pers. 1 di jurnal):
#   f_hat(xi) = integral_{-inf}^{+inf} f(x) * exp(-2*pi*i*xi*x) dx
# Karena komputer hanya bisa menghitung titik diskrit, kita mendekati integral
# dengan jumlah Riemann (Aturan Trapesium / Riemann Sum).
def cft_numerik(x_vals, f_vals, xi_vals):
    """
    Menghitung CFT secara numerik untuk array frekuensi `xi_vals`.
    Kompleksitas: O(M * N) -> jika M = N, maka O(N^2).
    """
    dx = x_vals[1] - x_vals[0]
    hasil = []
    for xi in xi_vals:
        # exp(-i * 2 * pi * xi * x) = cos(...) - i * sin(...)
        total = 0j
        for x, fx in zip(x_vals, f_vals):
            sudut = -2.0 * math.pi * xi * x
            total += fx * complex(math.cos(sudut), math.sin(sudut))
        hasil.append(total * dx)
    return np.array(hasil)


# ==============================================================================
# TAHAP 2: DISCRETE FOURIER TRANSFORM (DFT) — Dari Nol O(N^2)
# ==============================================================================
# Teori (Pers. 2 di jurnal):
#   X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2 * pi * k * n / N)
# Intuisi:
#   Untuk setiap frekuensi kandidat `k`, kita "mengalikan" sinyal `x[n]` dengan
#   gelombang sinus & kosinus frekuensi `k`, lalu menjumlahkannya. Jika sinyal
#   mengandung frekuensi `k`, hasil penjumlahannya akan besar (resonansi).
def dft_from_scratch(x):
    """Implementasi DFT murni dari nol dengan kompleksitas waktu O(N^2)."""
    N = len(x)
    X = [0j] * N
    for k in range(N):
        total = 0j
        for n in range(N):
            sudut = -2.0 * math.pi * k * n / N
            # Rumus Euler: e^(i*theta) = cos(theta) + i*sin(theta)
            w = complex(math.cos(sudut), math.sin(sudut))
            total += x[n] * w
        X[k] = total
    return np.array(X)


def idft_from_scratch(X):
    """Inverse DFT untuk merekonstruksi sinyal dari domain frekuensi ke waktu."""
    N = len(X)
    x = [0j] * N
    for n in range(N):
        total = 0j
        for k in range(N):
            sudut = 2.0 * math.pi * k * n / N
            w = complex(math.cos(sudut), math.sin(sudut))
            total += X[k] * w
        x[n] = total / N
    return np.array(x)


# ==============================================================================
# TAHAP 3: FAST FOURIER TRANSFORM (FFT) — Cooley-Tukey Radix-2 O(N log N)
# ==============================================================================
# Teori:
#   FFT menghasilkan angka yang IDENTIK dengan DFT, tetapi jauh lebih cepat
#   dengan strategi Divide & Conquer:
#     X[k]       = X_even[k] + W_N^k * X_odd[k]
#     X[k + N/2] = X_even[k] - W_N^k * X_odd[k]
#   di mana W_N^k = exp(-i * 2 * pi * k / N) disebut "twiddle factor".
def fft_from_scratch(x):
    """
    Implementasi FFT Cooley-Tukey Radix-2 rekursif dari nol.
    Catatan: Panjang N harus pangkat 2 (mis. 8, 16, 32, ..., 1024).
    """
    N = len(x)
    if N <= 1:
        return np.array(x, dtype=complex)
    if N % 2 != 0:
        # Fallback ke DFT jika N bukan pangkat 2
        return dft_from_scratch(x)

    even = fft_from_scratch(x[0::2])
    odd = fft_from_scratch(x[1::2])

    hasil = np.zeros(N, dtype=complex)
    half = N // 2
    for k in range(half):
        sudut = -2.0 * math.pi * k / N
        twiddle = complex(math.cos(sudut), math.sin(sudut)) * odd[k]
        hasil[k] = even[k] + twiddle
        hasil[k + half] = even[k] - twiddle
    return hasil


# ==============================================================================
# TAHAP 4: SHORT-TIME FOURIER TRANSFORM (STFT) — Waktu & Frekuensi
# ==============================================================================
# Teori (Pers. 3 di jurnal):
#   STFT{x(t)}(tau, omega) = integral x(t) * w(t - tau) * exp(-i*omega*t) dt
# Intuisi:
#   DFT/FFT kehilangan informasi "kapan" sebuah frekuensi muncul.
#   STFT memotong sinyal menjadi jendela-jendela kecil yang saling tumpang
#   tindih (overlapping), mengalikan dengan fungsi window (mis. Hann), lalu
#   menghitung FFT pada tiap jendela.
def hann_window(M):
    """Membuat fungsi jendela Hann dari nol: w[n] = 0.5 * (1 - cos(2*pi*n/(M-1)))."""
    return np.array([0.5 * (1.0 - math.cos(2.0 * math.pi * n / (M - 1))) for n in range(M)])


def stft_from_scratch(x, window_size=32, hop_size=8):
    """Menghitung STFT 1D dan mengembalikan matriks spektrogram."""
    w = hann_window(window_size)
    frames = []
    for start in range(0, len(x) - window_size + 1, hop_size):
        segmen = x[start:start + window_size] * w
        spektrum = fft_from_scratch(segmen)
        frames.append(spektrum[:window_size // 2])
    return np.array(frames).T  # shape: (frekuensi, waktu)


# ==============================================================================
# TAHAP 5: FRACTIONAL FOURIER TRANSFORM (FrFT) — Generalisasi Sudut
# ==============================================================================
# Teori (Pers. 4 di jurnal):
#   F_alpha(u) = integral K_alpha(x, u) * f(x) dx
# Intuisi:
#   Jika FT biasa merotasi sinyal sebesar 90 derajat (alpha = 1) di bidang
#   waktu-frekuensi, maka FrFT merotasi sinyal sebesar sudut phi = alpha * pi/2.
#   - alpha = 0 -> domain waktu asli
#   - alpha = 1 -> domain frekuensi (DFT/FFT biasa)
#   - 0 < alpha < 1 -> domain campuran waktu-frekuensi (sangat baik untuk chirp!)
def frft_from_scratch(x, alpha=0.5):
    """
    Aproksimasi diskrit FrFT berbasis kernel chirp (kompleksitas O(N^2)).
    Cocok untuk memahami bagaimana parameter alpha merotasi representasi sinyal.
    """
    N = len(x)
    # Kasus khusus
    if abs(alpha % 4.0) < 1e-9:
        return np.array(x, dtype=complex)
    if abs((alpha - 1.0) % 4.0) < 1e-9:
        return dft_from_scratch(x) / math.sqrt(N)

    phi = alpha * math.pi / 2.0
    sin_phi = math.sin(phi)
    cot_phi = math.cos(phi) / sin_phi
    csc_phi = 1.0 / sin_phi

    t = (np.arange(N) - N / 2.0) / math.sqrt(N)
    u = t.copy()
    hasil = np.zeros(N, dtype=complex)

    # Faktor konstanta kernel
    prefactor = complex(math.cos((math.pi / 4.0) - phi / 2.0),
                        math.sin((math.pi / 4.0) - phi / 2.0)) / math.sqrt(abs(sin_phi))

    for i, ui in enumerate(u):
        total = 0j
        for j, tj in enumerate(t):
            sudut = math.pi * (tj**2 * cot_phi - 2.0 * ui * tj * csc_phi + ui**2 * cot_phi)
            kernel = complex(math.cos(sudut), math.sin(sudut))
            total += x[j] * kernel
        hasil[i] = prefactor * total / math.sqrt(N)
    return hasil


# ==============================================================================
# TAHAP 6: NON-UNIFORM FOURIER TRANSFORM (NUFT) — Sampling Tidak Seragam
# ==============================================================================
# Teori (Pers. 5 di jurnal):
#   X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2 * pi * xi_n * k)
# Intuisi:
#   FFT mewajibkan data dicuplik (sampled) dengan jarak waktu yang seragam.
#   NUFT tidak punya batasan itu — `xi_n` boleh acak / tidak seragam.
def nuft_from_scratch(t_nonuniform, x_nonuniform, freqs):
    """Menghitung NUFT 1D secara langsung untuk titik sampel tak seragam."""
    hasil = np.zeros(len(freqs), dtype=complex)
    for i, f in enumerate(freqs):
        total = 0j
        for tn, xn in zip(t_nonuniform, x_nonuniform):
            sudut = -2.0 * math.pi * f * tn
            total += xn * complex(math.cos(sudut), math.sin(sudut))
        hasil[i] = total
    return hasil


# ==============================================================================
# TAHAP 7: SPARSE FOURIER TRANSFORM (SFT) — Sinyal Jarang (Sparse)
# ==============================================================================
# Teori (Pers. 7 di jurnal):
#   X[k] = sum_{n=0}^{K} x[n] * exp(-i * 2 * pi * k * n / N), dengan K << N.
# Intuisi:
#   Jika kita tahu sinyal hanya tersusun dari sedikit sekali frekuensi dominan
#   (mis. K=2 dari N=1024 titik), menghitung semua N komponen itu mubazir.
#   Versi edukasi ini memperlihatkan ide inti SFT: mendeteksi K kandidat
#   frekuensi paling kuat dengan proyeksi/sub-sampling sehingga kompleksitas
#   berkurang drastis untuk sinyal sparse.
def sft_edukasi(x, K=2):
    """
    Simulasi edukasi Sparse Fourier Transform (SFT):
    Hanya memproyeksikan & mempertahankan K komponen frekuensi paling dominan.
    """
    N = len(x)
    # Gunakan FFT pada versi kecil/sub-sampled untuk mencari kandidat cepat,
    # lalu verifikasi dengan proyeksi DFT hanya pada kandidat teratas.
    stride = max(1, N // max(16, 8 * K))
    sub_x = x[::stride]
    sub_spec = np.abs(fft_from_scratch(sub_x))
    M = len(sub_x)

    # Cari indeks puncak di sub-spektrum
    top_sub = np.argsort(sub_spec)[-K:]
    kandidat = set()
    for idx in top_sub:
        for alias in range(stride):
            k_cand = idx + alias * M
            if k_cand < N:
                kandidat.add(k_cand)

    # Evaluasi DFT hanya untuk frekuensi kandidat (jauh lebih sedikit dari N)
    hasil = {}
    for k in kandidat:
        total = 0j
        for n in range(N):
            sudut = -2.0 * math.pi * k * n / N
            total += x[n] * complex(math.cos(sudut), math.sin(sudut))
        hasil[k] = total

    # Ambil K frekuensi dengan magnitudo terbesar
    top_k = sorted(hasil.items(), key=lambda item: abs(item[1]), reverse=True)[:K]
    return dict(top_k)


# ==============================================================================
# EKSPERIMEN 1: ILUSTRASI NUMERIK & VERIFIKASI DFT vs FFT
# ==============================================================================
def demo_numerik_dasar():
    print("=" * 72)
    print("EKSPERIMEN 1: ILUSTRASI NUMERIK DFT vs FFT (N = 8)")
    print("=" * 72)
    x_kecil = np.array([1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0])
    X_dft = dft_from_scratch(x_kecil)
    X_fft = fft_from_scratch(x_kecil)
    x_rek = idft_from_scratch(X_dft).real
    mse = np.mean((x_kecil - x_rek) ** 2)

    print(f"Sinyal input x[n]  : {x_kecil}")
    print("k  | |DFT[k]| | |FFT[k]| | Selisih")
    print("-" * 38)
    for k in range(len(x_kecil)):
        print(f"{k:<2d} | {abs(X_dft[k]):8.4f} | {abs(X_fft[k]):8.4f} | {abs(X_dft[k] - X_fft[k]):.2e}")
    print(f"MSE rekonstruksi IDFT: {mse:.2e}
")


# ==============================================================================
# EKSPERIMEN 2: COMPUTATIONAL & PERFORMANCE COMPARISON (NON-MRI)
# ==============================================================================
def ukur_waktu_dan_memori(func, *args):
    """Mengukur waktu eksekusi (ms) dan puncak memori (KB)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    hasil = func(*args)
    t1 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return hasil, (t1 - t0) * 1000.0, peak / 1024.0


def benchmark_semua_varian():
    print("=" * 72)
    print("EKSPERIMEN 2: PERFORMANCE & COMPUTATIONAL COMPARISON (SINYAL 1D)")
    print("=" * 72)
    sizes = [32, 64, 128, 256]
    hasil_waktu = {nama: [] for nama in ["CFT", "DFT", "FFT", "STFT", "FrFT", "NUFT", "SFT"]}
    hasil_memori = {}

    for N in sizes:
        t, x = buat_sinyal_campuran(N=N, fs=float(N), freqs=(3.0, 7.0), amps=(1.0, 0.5))
        xi = np.arange(N, dtype=float)
        # Sampel tak seragam untuk NUFT
        rng = np.random.default_rng(42)
        t_nu = np.sort(rng.uniform(0, 1, N))
        x_nu = np.sin(2 * math.pi * 3.0 * t_nu) + 0.5 * np.sin(2 * math.pi * 7.0 * t_nu)

        _, dt_cft, m_cft = ukur_waktu_dan_memori(cft_numerik, t, x, xi)
        _, dt_dft, m_dft = ukur_waktu_dan_memori(dft_from_scratch, x)
        _, dt_fft, m_fft = ukur_waktu_dan_memori(fft_from_scratch, x)
        _, dt_stft, m_stft = ukur_waktu_dan_memori(stft_from_scratch, x, min(32, N), 8)
        _, dt_frft, m_frft = ukur_waktu_dan_memori(frft_from_scratch, x, 0.5)
        _, dt_nuft, m_nuft = ukur_waktu_dan_memori(nuft_from_scratch, t_nu, x_nu, xi)
        _, dt_sft, m_sft = ukur_waktu_dan_memori(sft_edukasi, x, 4)

        hasil_waktu["CFT"].append(dt_cft)
        hasil_waktu["DFT"].append(dt_dft)
        hasil_waktu["FFT"].append(dt_fft)
        hasil_waktu["STFT"].append(dt_stft)
        hasil_waktu["FrFT"].append(dt_frft)
        hasil_waktu["NUFT"].append(dt_nuft)
        hasil_waktu["SFT"].append(dt_sft)

        if N == sizes[-1]:
            hasil_memori = {
                "CFT": m_cft, "DFT": m_dft, "FFT": m_fft,
                "STFT": m_stft, "FrFT": m_frft, "NUFT": m_nuft, "SFT": m_sft,
            }

        print(
            f"N={N:<3d} | CFT={dt_cft:6.2f}ms | DFT={dt_dft:6.2f}ms | "
            f"FFT={dt_fft:5.2f}ms | STFT={dt_stft:5.2f}ms | "
            f"FrFT={dt_frft:6.2f}ms | NUFT={dt_nuft:6.2f}ms | SFT={dt_sft:5.2f}ms"
        )

    print("
Puncak Memori Python (KB) pada N=256:")
    for k, v in hasil_memori.items():
        print(f"  {k:<5s}: {v:8.2f} KB")

    return sizes, hasil_waktu, hasil_memori


# ==============================================================================
# EKSPERIMEN 3: GRAPHICAL COMPARISON (NON-MRI)
# ==============================================================================
def buat_visualisasi(sizes, hasil_waktu, hasil_memori):
    print("
Membuat grafik perbandingan (tersimpan sebagai 'fourier_comparison.png')...")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Comparative Analysis of Fourier Transform Variants (From Scratch, 1D Signals)",
                 fontsize=13, fontweight="bold")

    # 1. Execution Time vs Dataset Size (Mirip Figure 1 di jurnal)
    ax1 = axes[0, 0]
    for nama, waktu in hasil_waktu.items():
        ax1.plot(sizes, waktu, marker="o", linewidth=1.8, label=nama)
    ax1.set_title("Execution Time vs Dataset Size (N)")
    ax1.set_xlabel("Dataset Size (N)")
    ax1.set_ylabel("Execution Time (ms)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    # 2. Memory Usage Comparison (Mirip Figure 2 di jurnal)
    ax2 = axes[0, 1]
    names = list(hasil_memori.keys())
    mems = [hasil_memori[n] for n in names]
    bars = ax2.bar(names, mems, color="#4C78A8", edgecolor="black", alpha=0.85)
    ax2.set_title(f"Peak Memory Usage Comparison (N = {sizes[-1]})")
    ax2.set_ylabel("Memory (KB)")
    ax2.grid(True, axis="y", alpha=0.3)
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height(),
                 f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)

    # 3. STFT Spectrogram pada sinyal Chirp (Non-Stationary)
    ax3 = axes[1, 0]
    t_c, x_c = buat_sinyal_chirp(N=256, fs=256.0, f_start=5.0, f_end=60.0)
    spec = np.abs(stft_from_scratch(x_c, window_size=32, hop_size=4))
    im = ax3.imshow(spec, aspect="auto", origin="lower",
                    extent=[t_c[0], t_c[-1], 0, 128], cmap="viridis")
    ax3.set_title("STFT Spectrogram (Chirp Signal: 5 Hz -> 60 Hz)")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=ax3, label="Magnitude")

    # 4. Perbandingan FFT vs NUFT pada Sinyal Campuran
    ax4 = axes[1, 1]
    t_u, x_u = buat_sinyal_campuran(N=64, fs=64.0, freqs=(5.0, 15.0), amps=(1.0, 0.7))
    freqs = np.arange(32, dtype=float)
    mag_fft = np.abs(fft_from_scratch(x_u))[:32]
    rng = np.random.default_rng(7)
    t_nu = np.sort(rng.uniform(0, 1, 64))
    x_nu = np.sin(2 * math.pi * 5.0 * t_nu) + 0.7 * np.sin(2 * math.pi * 15.0 * t_nu)
    mag_nuft = np.abs(nuft_from_scratch(t_nu, x_nu, freqs))

    ax4.plot(freqs, mag_fft / np.max(mag_fft), label="FFT (Uniform)", linewidth=1.8)
    ax4.plot(freqs, mag_nuft / np.max(mag_nuft), "--", label="NUFT (Non-Uniform)", linewidth=1.6)
    ax4.set_title("Normalized Spectrum: FFT vs NUFT (5 Hz & 15 Hz)")
    ax4.set_xlabel("Frequency (Hz)")
    ax4.set_ylabel("Normalized Magnitude")
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("fourier_comparison.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    demo_numerik_dasar()
    sizes, hasil_waktu, hasil_memori = benchmark_semua_varian()
    buat_visualisasi(sizes, hasil_waktu, hasil_memori)
