"""
Library Matematis Mandiri untuk Fast Fourier Transform (FFT) Radix-2 Cooley-Tukey
dan Penghilangan Noise Sinyal Suara Domain Frekuensi.

Modul ini mengimplementasikan algoritma Fast Fourier Transform (FFT) Cooley-Tukey
Radix-2 Decimation-in-Time (DIT) dari nol tanpa memanggil `numpy.fft` maupun
`scipy.fft`, lengkap dengan tiga varian (rekursif, iteratif in-place, dan
iteratif butterfly tervektorisasi untuk audio panjang N = 65536), Inverse FFT
berbasis konjugasi, pembanding DFT langsung O(N^2), penghilangan noise domain
frekuensi (Hard & Soft Thresholding), metrik kualitas sinyal (SNR, MSE, korelasi
Pearson), verifikasi Teorema Parseval, serta utilitas baca/tulis berkas WAV.

RUMUS MATEMATIS:
1. Dekomposisi Cooley-Tukey Radix-2 DIT (N = 2^m):
   X[k]         = E[k] + W_N^k * O[k],    untuk k = 0, 1, ..., N/2 - 1
   X[k + N/2]   = E[k] - W_N^k * O[k]
   dengan:
   - E[k] = FFT dari sub-sinyal indeks genap  x[2r]
   - O[k] = FFT dari sub-sinyal indeks ganjil x[2r + 1]
   - Twiddle factor: W_N^k = exp(-i * 2*pi*k / N) = cos(2*pi*k/N) - i*sin(2*pi*k/N)
2. Inverse FFT (IFFT) Berbasis Konjugasi Kompleks:
   x[n] = (1 / N) * conj( FFT( conj(X[k]) ) )
3. Kompleksitas Waktu:
   - DFT langsung : O(N^2)
   - FFT Radix-2  : O(N log_2 N)
4. Penghilangan Noise Domain Frekuensi Berbasis Rata-Rata Magnitudo:
   M_bar = (1 / N) * sum_{k=0}^{N-1} |X[k]|
   tau   = gamma * M_bar
   - Hard Thresholding:
     X_fil[k] = X[k] jika |X[k]| >= tau, dan 0 jika |X[k]| < tau
   - Soft Thresholding (Shrinkage):
     X_fil[k] = max(|X[k]| - tau, 0) * exp(i * arg(X[k]))
5. Metrik Kualitas Sinyal:
   SNR (dB) = 10 * log10( sum(s[n]^2) / sum((s[n] - s_hat[n])^2) )
   MSE      = (1 / N) * sum((s[n] - s_hat[n])^2)
6. Teorema Parseval:
   sum_{n=0}^{N-1} |x[n]|^2 = (1 / N) * sum_{k=0}^{N-1} |X[k]|^2
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union
import wave

import numpy as np

Number = Union[int, float, complex]


def is_power_of_two(n: int) -> bool:
    """Memeriksa apakah bilangan bulat n merupakan pangkat dua (N = 2^m, n >= 1)."""
    return n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    """Mengembalikan bilangan pangkat dua terkecil yang >= n."""
    if n <= 0:
        raise ValueError("Panjang sinyal n harus lebih besar dari 0.")
    pangkat = 1
    while pangkat < n:
        pangkat <<= 1
    return pangkat


def pad_ke_pangkat_dua(x: Sequence[Number]) -> Tuple[List[complex], int]:
    """
    Melakukan zero-padding pada deret masukan hingga panjangnya menjadi 2^m.

    Parameter:
        x: Deret sinyal domain waktu atau frekuensi sepanjang L >= 1.

    Pengembalian:
        Tuple (daftar_kompleks_terpad, panjang_asli_L).
    """
    panjang_asli = len(x)
    if panjang_asli == 0:
        raise ValueError("Deret masukan tidak boleh kosong.")
    n_target = next_power_of_two(panjang_asli)
    terpad = [complex(v) for v in x]
    if n_target > panjang_asli:
        terpad.extend([0j] * (n_target - panjang_asli))
    return terpad, panjang_asli


def bit_reversal_index(indeks: int, jumlah_bit: int) -> int:
    """
    Membalik urutan `jumlah_bit` bit biner dari bilangan bulat `indeks`.

    Contoh (jumlah_bit = 3, N = 8):
        1 (001_2) -> 4 (100_2),  3 (011_2) -> 6 (110_2).
    """
    hasil = 0
    nilai = indeks
    for _ in range(jumlah_bit):
        hasil = (hasil << 1) | (nilai & 1)
        nilai >>= 1
    return hasil


def bit_reversal_permutation(x: Sequence[Number]) -> List[complex]:
    """
    Menyusun ulang elemen vektor x sepanjang N = 2^m menurut permutasi bit-reversal r(n).
    """
    n = len(x)
    if not is_power_of_two(n):
        raise ValueError(f"Panjang masukan harus pangkat dua (diterima N={n}).")
    jumlah_bit = n.bit_length() - 1
    hasil = [0j] * n
    for idx in range(n):
        hasil[bit_reversal_index(idx, jumlah_bit)] = complex(x[idx])
    return hasil


def dft_naive(x: Sequence[Number]) -> List[complex]:
    """
    Menghitung Discrete Fourier Transform (DFT) langsung O(N^2) sebagai pembanding.

    RUMUS MATEMATIS:
        X[k] = sum_{n=0}^{N-1} x[n] * [cos(2*pi*k*n / N) - i*sin(2*pi*k*n / N)]
    """
    n = len(x)
    if n == 0:
        raise ValueError("Deret masukan x tidak boleh kosong.")
    dua_pi_per_n = 2.0 * math.pi / n
    hasil: List[complex] = []
    for k in range(n):
        akumulator = 0j
        sudut_dasar = dua_pi_per_n * k
        for idx_n in range(n):
            theta = sudut_dasar * idx_n
            akumulator += complex(x[idx_n]) * complex(math.cos(theta), -math.sin(theta))
        hasil.append(akumulator)
    return hasil


def _siapkan_masukan_radix2(x: Sequence[Number], pad: bool) -> List[complex]:
    """Memvalidasi masukan tidak kosong dan panjang 2^m (atau zero-padding jika pad=True)."""
    n = len(x)
    if n == 0:
        raise ValueError("Deret masukan tidak boleh kosong.")
    if not is_power_of_two(n):
        if pad:
            terpad, _ = pad_ke_pangkat_dua(x)
            return terpad
        raise ValueError(
            f"Algoritma Radix-2 FFT memerlukan panjang N = 2^m (diterima N={n}). "
            "Aktifkan pad=True untuk zero-padding otomatis."
        )
    return [complex(v) for v in x]


def fft_radix2_recursive(x: Sequence[Number], pad: bool = False) -> List[complex]:
    """
    Menghitung Cooley-Tukey Radix-2 DIT FFT secara rekursif O(N log_2 N).

    RUMUS MATEMATIS:
        X[k]       = E[k] + W_N^k * O[k]
        X[k + N/2] = E[k] - W_N^k * O[k]
        W_N^k      = exp(-i * 2*pi*k / N) = cos(2*pi*k/N) - i*sin(2*pi*k/N)
    """
    data = _siapkan_masukan_radix2(x, pad=pad)

    def _rekursi(arr: List[complex]) -> List[complex]:
        n = len(arr)
        if n == 1:
            return arr
        # Pisahkan sub-sinyal indeks genap dan indeks ganjil
        genap = _rekursi(arr[0::2])
        ganjil = _rekursi(arr[1::2])

        setengah = n // 2
        hasil = [0j] * n
        dua_pi_per_n = 2.0 * math.pi / n
        for k in range(setengah):
            theta = dua_pi_per_n * k
            # Twiddle factor W_N^k = cos(theta) - i*sin(theta)
            twiddle = complex(math.cos(theta), -math.sin(theta))
            t_val = twiddle * ganjil[k]
            hasil[k] = genap[k] + t_val
            hasil[k + setengah] = genap[k] - t_val
        return hasil

    return _rekursi(data)


def fft_radix2_iterative(x: Sequence[Number], pad: bool = False) -> List[complex]:
    """
    Menghitung Cooley-Tukey Radix-2 DIT FFT secara iteratif butterfly in-place.

    Tahapan:
        1. Permutasi bit-reversal pada deret masukan.
        2. Loop log_2(N) tahap butterfly dengan ukuran blok m = 2, 4, 8, ..., N.
        3. Pada setiap pasangan butterfly:
              u = X[awal + k],   v = W_m^k * X[awal + k + m/2]
              X[awal + k] = u + v,   X[awal + k + m/2] = u - v
    """
    data = _siapkan_masukan_radix2(x, pad=pad)
    n = len(data)
    arr = bit_reversal_permutation(data)

    ukuran_blok = 2
    while ukuran_blok <= n:
        setengah = ukuran_blok // 2
        sudut_langkah = -2.0 * math.pi / ukuran_blok
        # Hitung twiddle factor langsung per tahap agar bebas akumulasi galat pembulatan
        twiddles = [
            complex(math.cos(sudut_langkah * k), math.sin(sudut_langkah * k))
            for k in range(setengah)
        ]

        for awal in range(0, n, ukuran_blok):
            for k in range(setengah):
                u = arr[awal + k]
                v = twiddles[k] * arr[awal + k + setengah]
                arr[awal + k] = u + v
                arr[awal + k + setengah] = u - v
        ukuran_blok <<= 1

    return arr


def fft_radix2_vectorized(x: Sequence[Number], pad: bool = False) -> np.ndarray:
    """
    Menghitung Cooley-Tukey Radix-2 DIT FFT iteratif dengan operasi butterfly
    tervektorisasi berbasis slicing NumPy (100% dari nol, TANPA memanggil
    `numpy.fft` maupun `scipy.fft`).

    RUMUS MATEMATIS (untuk setiap tahap s = 1..log_2(N), m = 2^s):
        W_m^k = cos(2*pi*k / m) - i*sin(2*pi*k / m),   k = 0..m/2 - 1
        U     = blok[:, :m/2]
        V     = blok[:, m/2:] * W_m
        blok[:, :m/2] = U + V
        blok[:, m/2:] = U - V

    Mampu memproses N = 65536 sampel audio dalam < 0.05 detik.
    """
    arr_awal = np.asarray(x, dtype=np.complex128)
    n_asli = arr_awal.size
    if n_asli == 0:
        raise ValueError("Deret masukan tidak boleh kosong.")

    if not is_power_of_two(n_asli):
        if pad:
            n_target = next_power_of_two(n_asli)
            terpad = np.zeros(n_target, dtype=np.complex128)
            terpad[:n_asli] = arr_awal
            arr_awal = terpad
        else:
            raise ValueError(
                f"Algoritma Radix-2 FFT memerlukan panjang N = 2^m (diterima N={n_asli}). "
                "Aktifkan pad=True untuk zero-padding otomatis."
            )

    n = arr_awal.size
    jumlah_bit = n.bit_length() - 1
    if jumlah_bit == 0:
        return arr_awal.copy()

    # Permutasi bit-reversal tervektorisasi untuk indeks 0..N-1
    indeks = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(jumlah_bit):
        rev = (rev << 1) | ((indeks >> b) & 1)
    data = arr_awal[rev].copy()

    # Loop log_2(N) tahap butterfly Cooley-Tukey Radix-2 DIT
    for tahap in range(1, jumlah_bit + 1):
        m = 1 << tahap
        setengah = m >> 1
        k = np.arange(setengah, dtype=np.float64)
        theta = (2.0 * np.pi / m) * k
        twiddle = np.cos(theta) - 1j * np.sin(theta)

        blok = data.reshape(-1, m)
        u = blok[:, :setengah].copy()
        v = blok[:, setengah:] * twiddle
        blok[:, :setengah] = u + v
        blok[:, setengah:] = u - v

    return data


def ifft_radix2(
    X: Sequence[Number],
    metode: str = "vectorized",
    pad: bool = False,
) -> Union[np.ndarray, List[complex]]:
    """
    Menghitung Inverse FFT (IFFT) memanfaatkan identitas konjugasi kompleks.

    RUMUS MATEMATIS:
        x[n] = (1 / N) * conj( FFT( conj(X[k]) ) )

    Parameter:
        X: Koefisien spektrum kompleks sepanjang N = 2^m.
        metode: Pilihan mesin FFT mandiri ('vectorized', 'iterative', 'recursive').
        pad: Jika True, melakukan zero-padding otomatis bila panjang bukan 2^m.
    """
    if len(X) == 0:
        raise ValueError("Deret koefisien X tidak boleh kosong.")

    if metode == "vectorized":
        konjugat_masuk = np.conjugate(np.asarray(X, dtype=np.complex128))
        hasil_fft = fft_radix2_vectorized(konjugat_masuk, pad=pad)
        return np.conjugate(hasil_fft) / float(hasil_fft.size)

    konjugat_list = [complex(v).conjugate() for v in X]
    if metode == "iterative":
        hasil_fft_list = fft_radix2_iterative(konjugat_list, pad=pad)
    elif metode == "recursive":
        hasil_fft_list = fft_radix2_recursive(konjugat_list, pad=pad)
    else:
        raise ValueError(f"Metode IFFT tidak dikenal: '{metode}'.")

    n_hasil = len(hasil_fft_list)
    return [v.conjugate() / float(n_hasil) for v in hasil_fft_list]


def bin_frekuensi_fft(n: int, fs: float, satu_sisi: bool = True) -> np.ndarray:
    """Memetakan bin frekuensi f_k = k * (fs / N) dalam satuan Hz."""
    if n <= 0 or fs <= 0.0:
        raise ValueError("Nilai n dan fs harus lebih besar dari 0.")
    batas = (n // 2) + 1 if satu_sisi else n
    return np.arange(batas, dtype=np.float64) * (float(fs) / float(n))


def hitung_ambang_spektral(X: Sequence[Number], faktor_gamma: float = 1.0) -> Tuple[float, float]:
    """
    Menghitung rata-rata magnitudo spektrum M_bar dan nilai ambang batas tau.

    RUMUS MATEMATIS:
        M_bar = (1 / N) * sum_{k=0}^{N-1} |X[k]|
        tau   = gamma * M_bar
    """
    if len(X) == 0:
        raise ValueError("Spektrum X tidak boleh kosong.")
    if faktor_gamma < 0.0:
        raise ValueError("Faktor pengali ambang gamma harus >= 0.")
    mag = np.abs(np.asarray(X, dtype=np.complex128))
    rata_rata = float(np.mean(mag))
    ambang = float(faktor_gamma) * rata_rata
    return rata_rata, ambang


def denoise_spektral_fft(
    sinyal: Sequence[float],
    faktor_gamma: float = 1.5,
    mode: str = "hard",
    metode_fft: str = "vectorized",
) -> Dict[str, Any]:
    """
    Menghilangkan noise pada sinyal suara melalui filtrasi ambang domain frekuensi.

    Alur Matematis:
        1. Zero-padding sinyal ke panjang N = 2^m jika diperlukan.
        2. Transformasi Forward FFT mandiri: X = FFT(x).
        3. Hitung M_bar = mean(|X|) dan ambang tau = gamma * M_bar.
        4. Terapkan filtrasi spektral:
           - 'hard': X_fil[k] = X[k] jika |X[k]| >= tau, selain itu 0.
           - 'soft': X_fil[k] = max(|X[k]| - tau, 0) * (X[k] / |X[k]|).
        5. Rekonstruksi sinyal bersih melalui IFFT mandiri: x_hat = Re(IFFT(X_fil)).
    """
    arr = np.asarray(sinyal, dtype=np.float64)
    panjang_asli = arr.size
    if panjang_asli == 0:
        raise ValueError("Sinyal masukan tidak boleh kosong.")
    if mode not in ("hard", "soft"):
        raise ValueError("Parameter mode harus 'hard' atau 'soft'.")

    # Forward FFT mandiri dengan padding otomatis bila perlu
    if metode_fft == "vectorized":
        X = fft_radix2_vectorized(arr, pad=True)
    elif metode_fft == "iterative":
        X = np.asarray(fft_radix2_iterative(arr.tolist(), pad=True), dtype=np.complex128)
    elif metode_fft == "recursive":
        X = np.asarray(fft_radix2_recursive(arr.tolist(), pad=True), dtype=np.complex128)
    else:
        raise ValueError(f"Metode FFT tidak dikenal: '{metode_fft}'.")

    n_fft = X.size
    rata_mag, ambang = hitung_ambang_spektral(X, faktor_gamma=faktor_gamma)
    mag = np.abs(X)

    if mode == "hard":
        mask_lolos = mag >= ambang
        X_filter = np.where(mask_lolos, X, 0.0 + 0.0j)
    else:
        # Soft thresholding mempertahankan fase exp(i * arg(X[k]))
        mag_baru = np.maximum(mag - ambang, 0.0)
        skala = np.divide(mag_baru, mag, out=np.zeros_like(mag), where=mag > 0.0)
        X_filter = X * skala
        mask_lolos = mag > ambang

    # Inverse FFT mandiri kembali ke domain waktu
    x_rek = np.asarray(ifft_radix2(X_filter, metode=metode_fft), dtype=np.complex128)
    sinyal_bersih = x_rek.real[:panjang_asli]
    persen_dihapus = 100.0 * (1.0 - float(np.mean(mask_lolos)))

    return {
        "sinyal_bersih": sinyal_bersih,
        "spektrum_awal": X,
        "spektrum_filter": X_filter,
        "rata_rata_magnitudo": rata_mag,
        "ambang_batas": ambang,
        "persen_bin_dihapus": persen_dihapus,
        "n_fft": n_fft,
        "mode": mode,
        "faktor_gamma": float(faktor_gamma),
    }


def hitung_mse(sinyal_referensi: Sequence[float], sinyal_uji: Sequence[float]) -> float:
    """
    Menghitung Mean Squared Error (MSE).

    RUMUS MATEMATIS:
        MSE = (1 / N) * sum_{n=0}^{N-1} (s[n] - s_hat[n])^2
    """
    s = np.asarray(sinyal_referensi, dtype=np.float64)
    s_hat = np.asarray(sinyal_uji, dtype=np.float64)
    if s.size == 0 or s.size != s_hat.size:
        raise ValueError("Kedua sinyal harus tidak kosong dan memiliki panjang sama.")
    return float(np.mean((s - s_hat) ** 2))


def hitung_snr_db(sinyal_referensi: Sequence[float], sinyal_uji: Sequence[float]) -> float:
    """
    Menghitung Signal-to-Noise Ratio (SNR) dalam desibel (dB).

    RUMUS MATEMATIS:
        SNR_dB = 10 * log10( sum(s[n]^2) / sum((s[n] - s_hat[n])^2) )
    """
    s = np.asarray(sinyal_referensi, dtype=np.float64)
    s_hat = np.asarray(sinyal_uji, dtype=np.float64)
    if s.size == 0 or s.size != s_hat.size:
        raise ValueError("Kedua sinyal harus tidak kosong dan memiliki panjang sama.")
    daya_sinyal = float(np.sum(s ** 2))
    daya_galat = float(np.sum((s - s_hat) ** 2))
    if daya_galat <= 1e-30:
        return float("inf")
    if daya_sinyal <= 1e-30:
        return float("-inf")
    return 10.0 * math.log10(daya_sinyal / daya_galat)


def hitung_korelasi_pearson(sinyal_referensi: Sequence[float], sinyal_uji: Sequence[float]) -> float:
    """
    Menghitung koefisien korelasi Pearson antara sinyal referensi dan sinyal uji.

    RUMUS MATEMATIS:
        r = sum((s - mean(s))*(s_hat - mean(s_hat))) / (||s - mean(s)|| * ||s_hat - mean(s_hat)||)
    """
    s = np.asarray(sinyal_referensi, dtype=np.float64)
    s_hat = np.asarray(sinyal_uji, dtype=np.float64)
    if s.size == 0 or s.size != s_hat.size:
        raise ValueError("Kedua sinyal harus tidak kosong dan memiliki panjang sama.")
    ds = s - np.mean(s)
    dh = s_hat - np.mean(s_hat)
    penyebut = float(np.linalg.norm(ds) * np.linalg.norm(dh))
    if penyebut <= 1e-30:
        return 0.0
    return float(np.dot(ds, dh) / penyebut)


def evaluasi_denoising(
    sinyal_asli: Sequence[float],
    sinyal_berderau: Sequence[float],
    sinyal_hasil: Sequence[float],
) -> Dict[str, float]:
    """Menghitung paket metrik evaluasi kualitas penghilangan noise (SNR, Delta-SNR, MSE, Pearson)."""
    snr_awal = hitung_snr_db(sinyal_asli, sinyal_berderau)
    snr_akhir = hitung_snr_db(sinyal_asli, sinyal_hasil)
    mse_awal = hitung_mse(sinyal_asli, sinyal_berderau)
    mse_akhir = hitung_mse(sinyal_asli, sinyal_hasil)
    kor_awal = hitung_korelasi_pearson(sinyal_asli, sinyal_berderau)
    kor_akhir = hitung_korelasi_pearson(sinyal_asli, sinyal_hasil)
    reduksi_mse = ((mse_awal - mse_akhir) / mse_awal * 100.0) if mse_awal > 0.0 else 0.0

    return {
        "snr_awal_db": snr_awal,
        "snr_akhir_db": snr_akhir,
        "delta_snr_db": snr_akhir - snr_awal,
        "mse_awal": mse_awal,
        "mse_akhir": mse_akhir,
        "reduksi_mse_persen": reduksi_mse,
        "korelasi_awal": kor_awal,
        "korelasi_akhir": kor_akhir,
    }


def verifikasi_parseval(
    x: Sequence[Number],
    X: Sequence[Number],
    tol: float = 1e-9,
) -> Dict[str, Union[float, bool]]:
    """
    Memverifikasi kekekalan energi Teorema Parseval:
        sum |x[n]|^2 == (1 / N) * sum |X[k]|^2
    """
    arr_x = np.asarray(x, dtype=np.complex128)
    arr_X = np.asarray(X, dtype=np.complex128)
    if arr_x.size == 0 or arr_x.size != arr_X.size:
        raise ValueError("Panjang x dan X harus sama dan tidak kosong.")
    e_waktu = float(np.sum(np.abs(arr_x) ** 2))
    e_freq = float(np.sum(np.abs(arr_X) ** 2)) / float(arr_x.size)
    selisih = abs(e_waktu - e_freq)
    return {
        "energi_waktu": e_waktu,
        "energi_frekuensi": e_freq,
        "selisih_absolut": selisih,
        "valid": bool(selisih <= tol * max(1.0, e_waktu)),
    }


def baca_wav_mono(path: Union[Path, str]) -> Tuple[int, np.ndarray]:
    """Membaca berkas audio WAV PCM menjadi sinyal mono float64 ternormalisasi [-1, 1]."""
    lokasi = Path(path)
    if not lokasi.is_file():
        raise FileNotFoundError(f"Berkas WAV tidak ditemukan: {lokasi}")

    with wave.open(str(lokasi), "rb") as berkas:
        fs = berkas.getframerate()
        kanal = berkas.getnchannels()
        lebar = berkas.getsampwidth()
        n_frame = berkas.getnframes()
        mentah = berkas.readframes(n_frame)

    if lebar == 2:
        data = np.frombuffer(mentah, dtype=np.int16).astype(np.float64) / 32768.0
    elif lebar == 1:
        data = (np.frombuffer(mentah, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif lebar == 4:
        data = np.frombuffer(mentah, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Lebar sampel PCM {lebar} byte belum didukung.")

    if kanal > 1:
        data = data.reshape(-1, kanal).mean(axis=1)
    return int(fs), data


def simpan_wav_mono(path: Union[Path, str], fs: int, sinyal: Sequence[float]) -> None:
    """Menyimpan sinyal float64 ternormalisasi ke berkas WAV mono 16-bit PCM."""
    lokasi = Path(path)
    lokasi.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(sinyal, dtype=np.float64)
    puncak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if puncak > 1.0:
        arr = arr / puncak
    pcm16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype(np.int16)

    with wave.open(str(lokasi), "wb") as berkas:
        berkas.setnchannels(1)
        berkas.setsampwidth(2)
        berkas.setframerate(int(fs))
        berkas.writeframes(pcm16.tobytes())


def ekstrak_segmen_energi_tertinggi(
    sinyal: Sequence[float],
    panjang: int = 65536,
) -> Tuple[np.ndarray, int]:
    """Mengambil potongan berurutan sepanjang `panjang` dengan total energi sinyal terbesar."""
    arr = np.asarray(sinyal, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Sinyal kosong.")
    if panjang <= 0:
        raise ValueError("Panjang segmen harus > 0.")
    if arr.size <= panjang:
        hasil = np.zeros(panjang, dtype=np.float64)
        hasil[: arr.size] = arr
        return hasil, 0
    kum = np.concatenate(([0.0], np.cumsum(arr ** 2)))
    energi = kum[panjang:] - kum[:-panjang]
    mulai = int(np.argmax(energi))
    return arr[mulai : mulai + panjang].copy(), mulai
