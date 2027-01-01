"""
Library Matematis Mandiri untuk Short-Time Fourier Transform (STFT).

Modul ini menyediakan implementasi penuh Short-Time Fourier Transform (STFT),
Inverse STFT (Weighted Overlap-Add), fungsi jendela (Hamming, Hann, Rectangular),
algoritma Cooley-Tukey Radix-2 FFT/IFFT tervektorisasi dari nol tanpa membungkus
``scipy.signal.stft`` maupun ``numpy.fft``, spektrogram daya/desibel, analisis
resolusi waktu-frekuensi, estimasi frekuensi dasar (f0) dengan interpolasi
parabola sub-bin, serta pemetaan frekuensi ke notasi nada standar musik.

RUMUS MATEMATIS:
1. Fungsi Jendela (Window Function) panjang M, n = 0, 1, ..., M - 1:
   - Hamming     : w[n] = 0.54 - 0.46 * cos(2 * pi * n / (M - 1))
   - Hann        : w[n] = 0.5 * (1 - cos(2 * pi * n / (M - 1)))
   - Rectangular : w[n] = 1

2. Frame Blocking (sinyal panjang L, panjang jendela M, hop size H):
   - Jumlah frame : K = floor((L - M) / H) + 1
   - Overlap      : O = M - H
   - Frame ke-m   : x_m[n] = x[m*H + n],  n = 0, ..., M - 1

3. Forward Discrete STFT (dengan zero-padding ke N_fft = 2^p >= M):
   - X[m, k] = sum_{n=0}^{M-1} x[m*H + n] * w[n] * exp(-i * 2*pi*k*n / N_fft)
   - Sumbu frekuensi satu sisi : f_k = k * (f_s / N_fft),  k = 0, ..., N_fft/2
   - Pusat waktu frame ke-m    : t_m = (m*H + M/2) / f_s

4. Inverse STFT (Rekonstruksi Weighted Overlap-Add):
   - y_m[r] = Re(IFFT(X[m, .]))[r],  r = 0, ..., M - 1
   - x_hat[n] = (sum_m w[n - m*H] * y_m[n - m*H]) / (sum_m w^2[n - m*H])

5. Spektrogram Daya & Skala Desibel:
   - P[m, k]    = |X[m, k]|^2
   - S_dB[m, k] = 20 * log10(|X[m, k]| + eps)

6. Resolusi Waktu-Frekuensi & Interpolasi Parabola Sub-Bin:
   - Delta_t = M / f_s,   Delta_f = f_s / M
   - delta = 0.5 * (alpha - gamma) / (alpha - 2*beta + gamma)
   - f0 = (k_peak + delta) * (f_s / N_fft)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def is_power_of_two(n: int) -> bool:
    """Memeriksa apakah bilangan bulat positif n merupakan pangkat dua (2^p)."""
    return isinstance(n, (int, np.integer)) and n > 0 and (int(n) & (int(n) - 1)) == 0


def next_power_of_two(n: int) -> int:
    """Mengembalikan bilangan pangkat dua terkecil N = 2^p yang memenuhi N >= n."""
    if not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError(f"Nilai n harus bilangan bulat >= 1, diterima: {n}")
    val = int(n)
    if is_power_of_two(val):
        return val
    return 1 << (val - 1).bit_length()


def hamming_window(length: int, periodic: bool = False) -> np.ndarray:
    """
    Membangun fungsi jendela Hamming secara eksplisit.

    RUMUS MATEMATIS:
        Simetris (default): w[n] = 0.54 - 0.46 * cos(2 * pi * n / (M - 1))
        Periodik          : w[n] = 0.54 - 0.46 * cos(2 * pi * n / M)
    """
    if not isinstance(length, (int, np.integer)) or int(length) < 1:
        raise ValueError(f"Panjang jendela harus >= 1, diterima: {length}")
    m = int(length)
    if m == 1:
        return np.ones(1, dtype=np.float64)
    n = np.arange(m, dtype=np.float64)
    denom = float(m) if periodic else float(m - 1)
    # w[n] = 0.54 - 0.46 * cos(2*pi*n / denom)
    return 0.54 - 0.46 * np.cos((2.0 * np.pi * n) / denom)


def hann_window(length: int, periodic: bool = False) -> np.ndarray:
    """
    Membangun fungsi jendela Hann (raised cosine) secara eksplisit.

    RUMUS MATEMATIS:
        Simetris (default): w[n] = 0.5 * (1 - cos(2 * pi * n / (M - 1)))
        Periodik          : w[n] = 0.5 * (1 - cos(2 * pi * n / M))
    """
    if not isinstance(length, (int, np.integer)) or int(length) < 1:
        raise ValueError(f"Panjang jendela harus >= 1, diterima: {length}")
    m = int(length)
    if m == 1:
        return np.ones(1, dtype=np.float64)
    n = np.arange(m, dtype=np.float64)
    denom = float(m) if periodic else float(m - 1)
    # w[n] = 0.5 * (1 - cos(2*pi*n / denom))
    return 0.5 * (1.0 - np.cos((2.0 * np.pi * n) / denom))


def rectangular_window(length: int) -> np.ndarray:
    """
    Membangun fungsi jendela Rectangular (boxcar).

    RUMUS MATEMATIS:
        w[n] = 1,  untuk n = 0, 1, ..., M - 1
    """
    if not isinstance(length, (int, np.integer)) or int(length) < 1:
        raise ValueError(f"Panjang jendela harus >= 1, diterima: {length}")
    return np.ones(int(length), dtype=np.float64)


def get_window(window_type: str, length: int, periodic: bool = False) -> np.ndarray:
    """Memilih dan membangkitkan array bobot jendela sesuai jenis yang diminta."""
    key = str(window_type).strip().lower()
    if key == "hamming":
        return hamming_window(length, periodic=periodic)
    if key in ("hann", "hanning"):
        return hann_window(length, periodic=periodic)
    if key in ("rectangular", "rect", "boxcar"):
        return rectangular_window(length)
    raise ValueError(
        f"Jenis jendela '{window_type}' tidak dikenali. "
        "Pilihan yang didukung: 'hamming', 'hann', 'rectangular'."
    )


def dft_direct(x: np.ndarray) -> np.ndarray:
    """
    Menghitung Discrete Fourier Transform (DFT) secara langsung dengan matriks Vandermonde.

    RUMUS MATEMATIS:
        X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2 * pi * k * n / N)

    Digunakan terutama untuk verifikasi ketelitian algoritma Radix-2 FFT pada N kecil.
    """
    arr = np.asarray(x, dtype=np.complex128)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Input DFT langsung harus berupa vektor 1D tidak kosong.")
    n_len = arr.shape[0]
    n = np.arange(n_len, dtype=np.float64)
    k = n.reshape((n_len, 1))
    # Faktor putar (twiddle matrix): W_N^{kn} = exp(-i * 2*pi*k*n / N)
    twiddle = np.exp(-2j * np.pi * k * n / float(n_len))
    return twiddle @ arr


def _bit_reversal_indices(n: int) -> np.ndarray:
    """Menghitung tabel permutasi bit-reversal untuk panjang pangkat dua N = 2^p."""
    bits = int(round(math.log2(n)))
    indices = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev = (rev << 1) | ((indices >> b) & 1)
    return rev


def _cooley_tukey_radix2(data: np.ndarray, inverse: bool = False) -> np.ndarray:
    """
    Inti algoritma Cooley-Tukey Radix-2 Decimation-in-Time (DIT) iteratif
    yang tervektorisasi pada sumbu terakhir (mendukung 1D maupun batch 2D frame).

    RUMUS MATEMATIS:
        Tahap butterfly berukuran s = 2^stage (half = s / 2):
            W_s^r = exp(sign * i * 2 * pi * r / s),  sign = -1 (FFT), +1 (IFFT)
            X_out[j]        = E[j] + W_s^r * O[j]
            X_out[j + half] = E[j] - W_s^r * O[j]
    """
    arr = np.asarray(data, dtype=np.complex128)
    if arr.ndim not in (1, 2):
        raise ValueError("Input FFT/IFFT harus berdimensi 1D atau 2D.")
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[np.newaxis, :]

    n_frames, n_len = arr.shape
    if not is_power_of_two(n_len):
        raise ValueError(
            f"Panjang FFT/IFFT Radix-2 harus pangkat dua (2^p), diterima: {n_len}"
        )

    if n_len == 1:
        out = arr.copy()
        return out[0] if was_1d else out

    # Langkah 1: Permutasi bit-reversal pada seluruh frame sekaligus
    rev_idx = _bit_reversal_indices(n_len)
    work = arr[:, rev_idx].copy()

    sign = 1.0 if inverse else -1.0
    size = 2
    # Langkah 2: Tahap butterfly iteratif dari ukuran 2 hingga N
    while size <= n_len:
        half = size // 2
        r = np.arange(half, dtype=np.float64)
        twiddle = np.exp(sign * 2j * np.pi * r / float(size))

        reshaped = work.reshape(n_frames, n_len // size, size)
        even = reshaped[:, :, :half].copy()
        odd_twiddled = reshaped[:, :, half:] * twiddle[np.newaxis, np.newaxis, :]

        reshaped[:, :, :half] = even + odd_twiddled
        reshaped[:, :, half:] = even - odd_twiddled
        size <<= 1

    if inverse:
        work /= float(n_len)

    return work[0] if was_1d else work


def fft_radix2(x: np.ndarray) -> np.ndarray:
    """
    Menghitung Fast Fourier Transform (FFT) maju dengan algoritma Cooley-Tukey Radix-2.

    RUMUS MATEMATIS:
        X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2 * pi * k * n / N),  N = 2^p
    """
    return _cooley_tukey_radix2(x, inverse=False)


def ifft_radix2(spectrum: np.ndarray) -> np.ndarray:
    """
    Menghitung Inverse Fast Fourier Transform (IFFT) dengan algoritma Cooley-Tukey Radix-2.

    RUMUS MATEMATIS:
        x[n] = (1 / N) * sum_{k=0}^{N-1} X[k] * exp(+i * 2 * pi * k * n / N),  N = 2^p
    """
    return _cooley_tukey_radix2(spectrum, inverse=True)


def frame_blocking(
    signal: np.ndarray,
    frame_length: int,
    hop_size: int,
    pad_end: bool = False,
) -> np.ndarray:
    """
    Memotong sinyal 1D panjang L menjadi K buah segmen (frame) tumpang tindih.

    RUMUS MATEMATIS:
        Tanpa padding ekor: K = floor((L - M) / H) + 1
        Overlap           : O = M - H
        frames[m, n]      = x[m * H + n],  m = 0, ..., K - 1,  n = 0, ..., M - 1
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim != 1 or sig.size == 0:
        raise ValueError("Sinyal masukan harus berupa array 1D yang tidak kosong.")
    if not isinstance(frame_length, (int, np.integer)) or int(frame_length) < 1:
        raise ValueError(f"frame_length harus >= 1, diterima: {frame_length}")
    if not isinstance(hop_size, (int, np.integer)) or int(hop_size) <= 0:
        raise ValueError(f"hop_size harus > 0, diterima: {hop_size}")

    m_len = int(frame_length)
    h_step = int(hop_size)
    sig_len = sig.shape[0]

    if not pad_end and m_len > sig_len:
        raise ValueError(
            f"frame_length ({m_len}) tidak boleh melebihi panjang sinyal ({sig_len})."
        )

    if pad_end:
        if sig_len < m_len:
            num_frames = 1
        else:
            num_frames = 1 + math.ceil((sig_len - m_len) / h_step)
        total_len = (num_frames - 1) * h_step + m_len
        if total_len > sig_len:
            sig = np.pad(sig, (0, total_len - sig_len), mode="constant")
    else:
        num_frames = (sig_len - m_len) // h_step + 1

    starts = np.arange(num_frames, dtype=np.int64) * h_step
    offsets = np.arange(m_len, dtype=np.int64)
    idx_matrix = starts[:, np.newaxis] + offsets[np.newaxis, :]
    return sig[idx_matrix]


def check_cola_condition(
    window: np.ndarray,
    hop_size: int,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """
    Memvalidasi kondisi Constant Overlap-Add (COLA) dan Non-Zero Overlap-Add (NOLA)
    untuk jendela w[n] dengan langkah pergeseran H.

    RUMUS MATEMATIS:
        COLA : sum_m w[n - m*H]   = C_1 (konstan) pada interior sinyal
        NOLA : sum_m w^2[n - m*H] > 0   pada seluruh titik rekonstruksi ISTFT
    """
    w = np.asarray(window, dtype=np.float64)
    m_len = w.shape[0]
    if hop_size <= 0:
        raise ValueError(f"hop_size harus > 0, diterima: {hop_size}")

    num_frames = max(6, int(math.ceil(3 * m_len / hop_size)) + 2)
    total_len = (num_frames - 1) * hop_size + m_len
    ola_sum = np.zeros(total_len, dtype=np.float64)
    w2_sum = np.zeros(total_len, dtype=np.float64)

    for m in range(num_frames):
        s = m * hop_size
        ola_sum[s : s + m_len] += w
        w2_sum[s : s + m_len] += w * w

    start_int = m_len
    end_int = total_len - m_len
    interior_ola = ola_sum[start_int:end_int]
    interior_w2 = w2_sum[start_int:end_int]

    mean_ola = float(np.mean(interior_ola)) if interior_ola.size else 0.0
    max_dev_ola = float(np.max(np.abs(interior_ola - mean_ola))) if interior_ola.size else 0.0
    rel_var_ola = max_dev_ola / mean_ola if mean_ola > 0 else float("inf")
    min_w2 = float(np.min(interior_w2)) if interior_w2.size else 0.0

    return {
        "is_cola": bool(rel_var_ola <= tol),
        "is_nola": bool(min_w2 > 1e-12),
        "cola_mean": mean_ola,
        "cola_rel_variation": rel_var_ola,
        "min_squared_overlap": min_w2,
    }


def stft(
    signal: np.ndarray,
    fs: float,
    frame_length: int = 1024,
    hop_size: int = 256,
    window_type: str = "hamming",
    n_fft: Optional[int] = None,
    center: bool = False,
    periodic: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Menghitung Forward Discrete Short-Time Fourier Transform (STFT) satu sisi.

    RUMUS MATEMATIS:
        X[m, k] = sum_{n=0}^{M-1} x[m*H + n] * w[n] * exp(-i * 2*pi*k*n / N_fft)
        f_k     = k * (f_s / N_fft),         k = 0, 1, ..., N_fft // 2
        t_m     = (m * H + M / 2) / f_s,     m = 0, 1, ..., K - 1  (jika center=False)

    Parameter:
        signal       : Sinyal waktu diskrit 1D.
        fs           : Frekuensi cuplik (Hz), harus > 0.
        frame_length : Panjang jendela M (sampel).
        hop_size     : Pergeseran antar-frame H (sampel), harus > 0.
        window_type  : Jenis jendela ('hamming', 'hann', 'rectangular').
        n_fft        : Panjang Radix-2 FFT (default: pangkat dua terkecil >= M).
        center       : Jika True, menambahkan zero-padding M//2 di kedua tepi sinyal.
        periodic     : Jika True, menggunakan varian jendela periodik.

    Mengembalikan:
        freqs        : Array 1D sumbu frekuensi satu sisi (Hz), panjang N_fft//2 + 1.
        times        : Array 1D pusat waktu tiap frame (detik), panjang K.
        stft_matrix  : Matriks kompleks 2D berbentuk (N_fft//2 + 1, K),
                       di mana elemen [k, m] merepresentasikan X[m, k].
    """
    if fs <= 0:
        raise ValueError(f"Frekuensi cuplik fs harus > 0, diterima: {fs}")
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim != 1 or sig.size == 0:
        raise ValueError("Sinyal masukan harus berupa array 1D yang tidak kosong.")
    if not isinstance(frame_length, (int, np.integer)) or int(frame_length) < 2:
        raise ValueError(f"frame_length harus >= 2, diterima: {frame_length}")
    if not isinstance(hop_size, (int, np.integer)) or int(hop_size) <= 0:
        raise ValueError(f"hop_size harus > 0, diterima: {hop_size}")

    m_len = int(frame_length)
    h_step = int(hop_size)

    if n_fft is None:
        n_fft_val = next_power_of_two(m_len)
    else:
        n_fft_val = int(n_fft)
        if n_fft_val < m_len:
            raise ValueError(
                f"n_fft ({n_fft_val}) tidak boleh lebih kecil dari frame_length ({m_len})."
            )
        if not is_power_of_two(n_fft_val):
            raise ValueError(
                f"n_fft harus pangkat dua (2^p) untuk Radix-2 FFT, diterima: {n_fft_val}"
            )

    if center:
        pad_width = m_len // 2
        sig_proc = np.pad(sig, (pad_width, pad_width), mode="constant")
        frames = frame_blocking(sig_proc, m_len, h_step, pad_end=True)
    else:
        if m_len > sig.shape[0]:
            raise ValueError(
                f"frame_length ({m_len}) tidak boleh melebihi panjang sinyal ({sig.shape[0]})."
            )
        frames = frame_blocking(sig, m_len, h_step, pad_end=False)

    win = get_window(window_type, m_len, periodic=periodic)
    windowed = frames * win[np.newaxis, :]

    if n_fft_val > m_len:
        padded_frames = np.zeros((frames.shape[0], n_fft_val), dtype=np.float64)
        padded_frames[:, :m_len] = windowed
    else:
        padded_frames = windowed

    # Transformasi Fourier cepat Cooley-Tukey Radix-2 tervektorisasi untuk semua frame
    full_spectrum = fft_radix2(padded_frames)
    n_bins = n_fft_val // 2 + 1
    one_sided = full_spectrum[:, :n_bins].T  # Bentuk: (n_bins, num_frames)

    freqs = np.arange(n_bins, dtype=np.float64) * (float(fs) / float(n_fft_val))
    num_frames = frames.shape[0]
    if center:
        times = (np.arange(num_frames, dtype=np.float64) * h_step) / float(fs)
    else:
        times = (np.arange(num_frames, dtype=np.float64) * h_step + m_len / 2.0) / float(fs)

    return freqs, times, one_sided


def istft(
    stft_matrix: np.ndarray,
    frame_length: int,
    hop_size: int,
    window_type: str = "hamming",
    n_fft: Optional[int] = None,
    original_length: Optional[int] = None,
    center: bool = False,
    periodic: bool = False,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Merekonstruksi sinyal domain waktu dari matriks STFT satu sisi menggunakan
    metode Inverse STFT Weighted Overlap-Add (Griffin-Lim / NOLA).

    RUMUS MATEMATIS:
        Spektrum dua sisi Hermitian: X[m, N_fft - k] = conj(X[m, k])
        y_m[r]   = Re(IFFT(X[m, .]))[r],   r = 0, ..., M - 1
        x_hat[n] = (sum_m w[n - m*H] * y_m[n - m*H]) / (sum_m w^2[n - m*H])

    Dengan syarat NOLA (sum_m w^2 > 0), x_hat[n] merekonstruksi sinyal asli x[n]
    secara eksak hingga ketelitian mesin pada seluruh interior sinyal (dan penuh
    jika center=True).
    """
    z_mat = np.asarray(stft_matrix, dtype=np.complex128)
    if z_mat.ndim != 2 or z_mat.size == 0:
        raise ValueError("stft_matrix harus berupa matriks kompleks 2D tidak kosong.")
    if not isinstance(frame_length, (int, np.integer)) or int(frame_length) < 2:
        raise ValueError(f"frame_length harus >= 2, diterima: {frame_length}")
    if not isinstance(hop_size, (int, np.integer)) or int(hop_size) <= 0:
        raise ValueError(f"hop_size harus > 0, diterima: {hop_size}")

    n_bins, num_frames = z_mat.shape
    inferred_nfft = 2 * (n_bins - 1)
    n_fft_val = inferred_nfft if n_fft is None else int(n_fft)
    if n_fft_val != inferred_nfft:
        raise ValueError(
            f"n_fft ({n_fft_val}) tidak konsisten dengan jumlah bin frekuensi "
            f"stft_matrix ({n_bins}, seharusnya n_fft = {inferred_nfft})."
        )
    if not is_power_of_two(n_fft_val):
        raise ValueError(f"n_fft harus pangkat dua, diterima: {n_fft_val}")
    if int(frame_length) > n_fft_val:
        raise ValueError("frame_length tidak boleh melebihi n_fft.")

    m_len = int(frame_length)
    h_step = int(hop_size)
    win = get_window(window_type, m_len, periodic=periodic)

    # Susun spektrum dua sisi dengan simetri konjugat Hermitian
    frames_one_sided = z_mat.T  # Bentuk: (num_frames, n_bins)
    full_spec = np.empty((num_frames, n_fft_val), dtype=np.complex128)
    full_spec[:, :n_bins] = frames_one_sided
    if n_bins > 2:
        full_spec[:, n_bins:] = np.conj(frames_one_sided[:, -2:0:-1])

    # IFFT Radix-2 per frame dan potong ke panjang jendela M
    time_frames = np.real(ifft_radix2(full_spec))[:, :m_len]

    # Akumulasi Weighted Overlap-Add: pembilang w*y_m dan penyebut w^2
    output_len = (num_frames - 1) * h_step + m_len
    numerator = np.zeros(output_len, dtype=np.float64)
    denominator = np.zeros(output_len, dtype=np.float64)
    win_sq = win * win

    for m in range(num_frames):
        start = m * h_step
        numerator[start : start + m_len] += time_frames[m] * win
        denominator[start : start + m_len] += win_sq

    reconstructed = np.zeros(output_len, dtype=np.float64)
    valid_mask = denominator > eps
    reconstructed[valid_mask] = numerator[valid_mask] / denominator[valid_mask]

    if center:
        pad_width = m_len // 2
        reconstructed = reconstructed[pad_width:]
        if original_length is not None:
            reconstructed = reconstructed[: int(original_length)]
        elif reconstructed.shape[0] > pad_width:
            reconstructed = reconstructed[:-pad_width]
    elif original_length is not None:
        target = int(original_length)
        if reconstructed.shape[0] >= target:
            reconstructed = reconstructed[:target]
        else:
            reconstructed = np.pad(reconstructed, (0, target - reconstructed.shape[0]))

    return reconstructed


def power_spectrogram(stft_matrix: np.ndarray) -> np.ndarray:
    """
    Menghitung spektrogram daya dari matriks STFT kompleks.

    RUMUS MATEMATIS:
        P[m, k] = |X[m, k]|^2 = Re(X[m, k])^2 + Im(X[m, k])^2
    """
    z_mat = np.asarray(stft_matrix, dtype=np.complex128)
    return np.real(z_mat) ** 2 + np.imag(z_mat) ** 2


def magnitude_db(
    stft_matrix: np.ndarray,
    eps: float = 1e-12,
    reference: Union[float, str] = 1.0,
) -> np.ndarray:
    """
    Mengonversi magnitudo spektrogram STFT ke skala desibel (dB).

    RUMUS MATEMATIS:
        S_dB[m, k] = 20 * log10(|X[m, k]| / ref + eps)
    """
    mag = np.abs(np.asarray(stft_matrix, dtype=np.complex128))
    if isinstance(reference, str) and reference.strip().lower() == "max":
        ref_val = float(np.max(mag))
        if ref_val <= eps:
            ref_val = 1.0
    else:
        ref_val = float(reference)
        if ref_val <= 0.0:
            raise ValueError(f"Nilai reference dB harus > 0, diterima: {reference}")
    return 20.0 * np.log10((mag / ref_val) + eps)


def time_frequency_resolution(
    fs: float,
    frame_length: int,
    n_fft: Optional[int] = None,
) -> Dict[str, float]:
    """
    Menghitung metrik resolusi waktu dan frekuensi sesuai Prinsip Ketidakpastian
    Heisenberg-Gabor.

    RUMUS MATEMATIS:
        Delta_t          = M / f_s
        Delta_f          = f_s / M
        Bin spacing      = f_s / N_fft
        Produk batas     = Delta_t * Delta_f = 1.0  (Gabor kontinu: sigma_t * sigma_f >= 1 / (4*pi))
    """
    if fs <= 0 or frame_length <= 0:
        raise ValueError("fs dan frame_length harus bernilai positif.")
    n_fft_val = int(frame_length if n_fft is None else n_fft)
    delta_t = float(frame_length) / float(fs)
    delta_f = float(fs) / float(frame_length)
    bin_spacing = float(fs) / float(n_fft_val)
    return {
        "delta_t_s": delta_t,
        "delta_f_hz": delta_f,
        "bin_spacing_hz": bin_spacing,
        "time_freq_product": delta_t * delta_f,
        "gabor_lower_bound": 1.0 / (4.0 * math.pi),
    }


def parabolic_interpolation(
    values: np.ndarray,
    peak_idx: int,
) -> Tuple[float, float]:
    """
    Melakukan interpolasi parabola 3-titik di sekitar indeks puncak diskrit
    untuk memperoleh lokasi puncak sub-bin berpresisi tinggi.

    RUMUS MATEMATIS:
        alpha = y[p - 1],  beta = y[p],  gamma = y[p + 1]
        delta = 0.5 * (alpha - gamma) / (alpha - 2*beta + gamma)
        p_refined = p + delta
        y_refined = beta - 0.25 * (alpha - gamma) * delta
    """
    arr = np.asarray(values, dtype=np.float64)
    p = int(peak_idx)
    if p <= 0 or p >= arr.size - 1:
        return float(p), float(arr[p])
    alpha = float(arr[p - 1])
    beta = float(arr[p])
    gamma = float(arr[p + 1])
    denom = alpha - 2.0 * beta + gamma
    if abs(denom) < 1e-15:
        return float(p), beta
    delta = 0.5 * (alpha - gamma) / denom
    delta = max(-0.5, min(0.5, delta))
    y_refined = beta - 0.25 * (alpha - gamma) * delta
    return float(p) + delta, y_refined


def estimate_fundamental_frequency(
    signal: np.ndarray,
    fs: float,
    frame_length: int = 2048,
    hop_size: int = 512,
    window_type: str = "hamming",
    n_fft: Optional[int] = None,
    f_min: float = 50.0,
    f_max: Optional[float] = None,
    use_parabolic: bool = True,
) -> Dict[str, Any]:
    """
    Mengestimasi frekuensi dasar (f0) sinyal akustik menggunakan STFT pada frame
    berenergi puncak disertai interpolasi parabola sub-bin pada spektrum log-magnitudo.

    RUMUS MATEMATIS:
        Energi frame  : E[m] = sum_k |X[m, k]|^2
        Frame puncak  : m*   = argmax_m E[m]
        Bin puncak    : k*   = argmax_{f_min <= f_k <= f_max} |X[m*, k]|
        f0_estimasi   : (k* + delta_parabola) * (f_s / N_fft)
    """
    freqs, times, z_mat = stft(
        signal=signal,
        fs=fs,
        frame_length=frame_length,
        hop_size=hop_size,
        window_type=window_type,
        n_fft=n_fft,
        center=False,
    )
    n_fft_val = 2 * (freqs.shape[0] - 1)
    mag = np.abs(z_mat)

    # Pilih frame dengan energi spektral maksimum (onset/resonansi terkuat)
    frame_energies = np.sum(mag * mag, axis=0)
    peak_frame_idx = int(np.argmax(frame_energies))
    peak_spectrum = mag[:, peak_frame_idx]

    upper_limit = (fs / 2.0) if f_max is None else float(f_max)
    valid_indices = np.where((freqs >= float(f_min)) & (freqs <= upper_limit))[0]
    if valid_indices.size == 0:
        raise ValueError(
            f"Tidak ada bin frekuensi dalam rentang [{f_min}, {upper_limit}] Hz."
        )

    local_peak = int(np.argmax(peak_spectrum[valid_indices]))
    peak_bin = int(valid_indices[local_peak])

    if use_parabolic and 0 < peak_bin < peak_spectrum.size - 1:
        log_mag = np.log(peak_spectrum + 1e-12)
        refined_bin, _ = parabolic_interpolation(log_mag, peak_bin)
        f0_hz = refined_bin * (float(fs) / float(n_fft_val))
    else:
        f0_hz = float(freqs[peak_bin])

    return {
        "f0_hz": float(f0_hz),
        "peak_bin": peak_bin,
        "peak_frame_idx": peak_frame_idx,
        "peak_time_s": float(times[peak_frame_idx]),
        "peak_magnitude": float(peak_spectrum[peak_bin]),
        "freqs": freqs,
        "times": times,
        "stft_matrix": z_mat,
        "peak_spectrum": peak_spectrum,
    }


def frequency_to_note(freq_hz: float, a4_hz: float = 440.0) -> Dict[str, Any]:
    """
    Memetakan nilai frekuensi (Hz) ke notasi nada standar musik (Equal Temperament, A4 = 440 Hz).

    RUMUS MATEMATIS:
        n_MIDI   = 69 + 12 * log2(f / 440)
        f_std    = 440 * 2^((round(n_MIDI) - 69) / 12)
        dev_cent = 1200 * log2(f / f_std)
    """
    if freq_hz <= 0.0:
        raise ValueError(f"Frekuensi harus > 0 Hz, diterima: {freq_hz}")
    midi_float = 69.0 + 12.0 * math.log2(float(freq_hz) / float(a4_hz))
    midi_int = int(round(midi_float))
    note_idx = midi_int % 12
    octave = (midi_int // 12) - 1
    note_label = f"{NOTE_NAMES[note_idx]}{octave}"
    std_freq = float(a4_hz) * (2.0 ** ((midi_int - 69) / 12.0))
    cents_off = 1200.0 * math.log2(float(freq_hz) / std_freq)
    return {
        "note": note_label,
        "midi": midi_int,
        "standard_freq_hz": std_freq,
        "cents_deviation": cents_off,
    }


def note_to_frequency(note_name: str, a4_hz: float = 440.0) -> float:
    """
    Mengonversi nama nada standar (mis. 'A4', 'A#4', 'C6') ke frekuensi (Hz).

    RUMUS MATEMATIS:
        f = 440 * 2^((n_MIDI - 69) / 12)
    """
    cleaned = note_name.strip().upper()
    if len(cleaned) < 2:
        raise ValueError(f"Format nada tidak valid: '{note_name}'")
    if len(cleaned) >= 3 and cleaned[1] == "#":
        pitch_class = cleaned[:2]
        octave_str = cleaned[2:]
    else:
        pitch_class = cleaned[:1]
        octave_str = cleaned[1:]
    if pitch_class not in NOTE_NAMES:
        raise ValueError(f"Nama nada tidak dikenali: '{note_name}'")
    octave = int(octave_str)
    midi_num = (octave + 1) * 12 + NOTE_NAMES.index(pitch_class)
    return float(a4_hz) * (2.0 ** ((midi_num - 69) / 12.0))


def calculate_frequency_error(
    measured_hz: float,
    reference_hz: float,
) -> Tuple[float, float]:
    """
    Menghitung persentase galat relatif dan persentase akurasi frekuensi.

    RUMUS MATEMATIS:
        Galat (%)   = |f_ukur - f_standar| / f_standar * 100
        Akurasi (%) = 100 - Galat (%)
    """
    if reference_hz <= 0.0:
        raise ValueError(f"Frekuensi referensi harus > 0 Hz, diterima: {reference_hz}")
    error_pct = abs(float(measured_hz) - float(reference_hz)) / float(reference_hz) * 100.0
    accuracy_pct = 100.0 - error_pct
    return error_pct, accuracy_pct
