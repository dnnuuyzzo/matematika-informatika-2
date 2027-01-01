"""
Library Matematis Mandiri untuk Discrete Fourier Transform (DFT).

Modul ini menyediakan implementasi penuh Discrete Fourier Transform (DFT)
dan Inverse Discrete Fourier Transform (IDFT) dari definisi matematis murni
tanpa memanggil fungsi FFT bawaan pustaka eksternal (`numpy.fft` maupun
`scipy.fft`). Modul dilengkapi perhitungan spektrum amplitudo, magnitudo,
energi ternormalisasi, spektrum fase, ekstraksi puncak frekuensi, verifikasi
Teorema Parseval, verifikasi simetri konjugat, serta utilitas pembacaan
berkas audio WAV mono dan ekstraksi segmen aktif berenergi tertinggi.

RUMUS MATEMATIS:
1. Forward DFT:
   X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2*pi*k*n / N)
        = sum_{n=0}^{N-1} x[n] * [cos(2*pi*k*n / N) - i*sin(2*pi*k*n / N)]
2. Inverse DFT (IDFT):
   x[n] = (1 / N) * sum_{k=0}^{N-1} X[k] * exp(+i * 2*pi*k*n / N)
3. Pemetaan Bin Frekuensi, Resolusi Frekuensi, dan Batas Nyquist:
   f_k = k * (f_s / N),   Delta_f = f_s / N,   f_Nyq = f_s / 2
4. Spektrum Amplitudo Satu Sisi (sinyal riil):
   A[0] = |X[0]| / N
   A[k] = 2 * |X[k]| / N,   untuk 0 < k < N/2
   A[N/2] = |X[N/2]| / N,   jika N genap
5. Spektrum Fase:
   phi[k] = atan2(Im(X[k]), Re(X[k]))
6. Teorema Parseval Diskrit:
   sum_{n=0}^{N-1} |x[n]|^2 = (1 / N) * sum_{k=0}^{N-1} |X[k]|^2
7. Simetri Konjugat (sinyal riil):
   X[N - k] = conj(X[k]),   untuk k = 1, ..., floor((N - 1) / 2)
"""

from __future__ import annotations

import cmath
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union
import wave

import numpy as np

Number = Union[int, float, complex]


def _validasi_sinyal_tidak_kosong(data: Sequence[Number], nama: str = "x") -> int:
    """Memastikan deret masukan tidak kosong dan mengembalikan panjang N."""
    n = len(data)
    if n == 0:
        raise ValueError(f"Deret masukan '{nama}' tidak boleh kosong (N harus >= 1).")
    return n


def dft_manual(x: Sequence[Number]) -> List[complex]:
    """
    Menghitung Discrete Fourier Transform (DFT) dengan loop eksplisit murni Python.

    RUMUS MATEMATIS:
        X[k] = sum_{n=0}^{N-1} x[n] * [cos(2*pi*k*n / N) - i*sin(2*pi*k*n / N)]

    Parameter:
        x: Barisan sinyal diskrit domain waktu (riil atau kompleks) sepanjang N.

    Pengembalian:
        Daftar koefisien Fourier kompleks X[0..N-1] dengan kompleksitas O(N^2).
    """
    n = _validasi_sinyal_tidak_kosong(x, "x")
    dua_pi_per_n = 2.0 * math.pi / n
    hasil: List[complex] = []

    for k in range(n):
        akumulator = 0j
        sudut_dasar = dua_pi_per_n * k
        for idx_n in range(n):
            theta = sudut_dasar * idx_n
            # Faktor basis kompleks exp(-i * theta) = cos(theta) - i * sin(theta)
            basis = complex(math.cos(theta), -math.sin(theta))
            akumulator += complex(x[idx_n]) * basis
        hasil.append(akumulator)
    return hasil


def idft_manual(X: Sequence[Number]) -> List[complex]:
    """
    Menghitung Inverse Discrete Fourier Transform (IDFT) dengan loop eksplisit murni Python.

    RUMUS MATEMATIS:
        x[n] = (1 / N) * sum_{k=0}^{N-1} X[k] * [cos(2*pi*k*n / N) + i*sin(2*pi*k*n / N)]

    Parameter:
        X: Barisan koefisien domain frekuensi sepanjang N.

    Pengembalian:
        Daftar sinyal hasil rekonstruksi x[0..N-1] dalam tipe kompleks.
    """
    n = _validasi_sinyal_tidak_kosong(X, "X")
    dua_pi_per_n = 2.0 * math.pi / n
    faktor_skala = 1.0 / n
    hasil: List[complex] = []

    for idx_n in range(n):
        akumulator = 0j
        sudut_dasar = dua_pi_per_n * idx_n
        for k in range(n):
            theta = sudut_dasar * k
            # Faktor basis invers exp(+i * theta) = cos(theta) + i * sin(theta)
            basis = complex(math.cos(theta), math.sin(theta))
            akumulator += complex(X[k]) * basis
        hasil.append(akumulator * faktor_skala)
    return hasil


def matriks_dft(n: int) -> np.ndarray:
    """
    Membangun matriks transformasi DFT berukuran N x N.

    RUMUS MATEMATIS:
        W[k, n] = exp(-i * 2*pi*k*n / N)
                = cos(2*pi*k*n / N) - i * sin(2*pi*k*n / N)

    Parameter:
        n: Jumlah titik sampel N (harus bilangan bulat >= 1).

    Pengembalian:
        Array kompleks 2D NumPy berukuran (N, N).
    """
    if n <= 0:
        raise ValueError("Jumlah titik sampel N harus lebih besar dari 0.")
    indeks_k = np.arange(n, dtype=np.float64)[:, None]
    indeks_n = np.arange(n, dtype=np.float64)[None, :]
    theta = (2.0 * np.pi / n) * (indeks_k * indeks_n)
    return np.cos(theta) - 1j * np.sin(theta)


def dft_matrix(x: Sequence[Number]) -> np.ndarray:
    """
    Menghitung Forward DFT melalui perkalian matriks transformasi X = W @ x.

    Metode ini tetap menerapkan definisi aljabar linear DFT O(N^2) secara
    langsung tanpa memanggil fungsi FFT eksternal, namun jauh lebih efisien
    untuk blok sinyal audio seperti N = 1024.

    RUMUS MATEMATIS:
        X = W * x,   dengan W[k, n] = exp(-i * 2*pi*k*n / N)

    Parameter:
        x: Vektor sinyal domain waktu sepanjang N.

    Pengembalian:
        Array kompleks 1D NumPy berisi koefisien X[0..N-1].
    """
    n = _validasi_sinyal_tidak_kosong(x, "x")
    vektor_x = np.asarray(x, dtype=np.complex128)
    W = matriks_dft(n)
    return W @ vektor_x


def idft_matrix(X: Sequence[Number]) -> np.ndarray:
    """
    Menghitung Inverse DFT melalui perkalian matriks konjugat x = (1/N) * W^H @ X.

    RUMUS MATEMATIS:
        x = (1 / N) * conj(W)^T * X,   dengan W^H[n, k] = exp(+i * 2*pi*k*n / N)

    Parameter:
        X: Vektor koefisien Fourier sepanjang N.

    Pengembalian:
        Array kompleks 1D NumPy hasil rekonstruksi x[0..N-1].
    """
    n = _validasi_sinyal_tidak_kosong(X, "X")
    vektor_X = np.asarray(X, dtype=np.complex128)
    W_konjugat = np.conjugate(matriks_dft(n)).T
    return (W_konjugat @ vektor_X) / float(n)


def resolusi_frekuensi(n: int, fs: float) -> float:
    """
    Menghitung jarak antar-bin frekuensi (resolusi frekuensi) Delta_f.

    RUMUS MATEMATIS:
        Delta_f = f_s / N
    """
    if n <= 0:
        raise ValueError("Jumlah sampel N harus > 0.")
    if fs <= 0.0:
        raise ValueError("Frekuensi sampling fs harus > 0.")
    return float(fs) / float(n)


def frekuensi_nyquist(fs: float) -> float:
    """
    Menghitung batas frekuensi Nyquist untuk laju pencuplikan fs.

    RUMUS MATEMATIS:
        f_Nyq = f_s / 2
    """
    if fs <= 0.0:
        raise ValueError("Frekuensi sampling fs harus > 0.")
    return 0.5 * float(fs)


def bin_frekuensi(n: int, fs: float, satu_sisi: bool = True) -> np.ndarray:
    """
    Memetakan indeks bin k menjadi frekuensi diskrit f_k dalam satuan Hz.

    RUMUS MATEMATIS:
        f_k = k * (f_s / N)
        Untuk spektrum satu sisi sinyal riil: k = 0, 1, ..., floor(N / 2).

    Parameter:
        n: Jumlah titik sampel DFT.
        fs: Frekuensi sampling dalam Hz.
        satu_sisi: Jika True, hanya mengembalikan bin 0 hingga Nyquist (N//2).

    Pengembalian:
        Array float64 berisi frekuensi masing-masing bin dalam Hz.
    """
    df = resolusi_frekuensi(n, fs)
    batas = (n // 2) + 1 if satu_sisi else n
    return np.arange(batas, dtype=np.float64) * df


def spektrum_magnitudo(X: Sequence[Number], satu_sisi: bool = True) -> np.ndarray:
    """
    Menghitung spektrum magnitudo |X[k]| = sqrt(Re(X[k])^2 + Im(X[k])^2).

    Parameter:
        X: Koefisien Fourier kompleks sepanjang N.
        satu_sisi: Jika True, mengambil bin 0 sampai N//2.

    Pengembalian:
        Array float64 spektrum magnitudo.
    """
    n = _validasi_sinyal_tidak_kosong(X, "X")
    arr = np.asarray(X, dtype=np.complex128)
    batas = (n // 2) + 1 if satu_sisi else n
    return np.abs(arr[:batas])


def spektrum_amplitudo(X: Sequence[Number]) -> np.ndarray:
    """
    Menghitung spektrum amplitudo satu sisi (single-sided amplitude spectrum)
    yang bersesuaian langsung dengan amplitudo puncak komponen sinusoidal sinyal riil.

    RUMUS MATEMATIS:
        A[0]   = |X[0]| / N
        A[k]   = 2 * |X[k]| / N   untuk 0 < k < N/2
        A[N/2] = |X[N/2]| / N     (khusus N genap)

    Parameter:
        X: Koefisien Fourier kompleks sepanjang N.

    Pengembalian:
        Array float64 spektrum amplitudo satu sisi panjang (N//2 + 1).
    """
    n = _validasi_sinyal_tidak_kosong(X, "X")
    mag = spektrum_magnitudo(X, satu_sisi=True)
    amp = (2.0 * mag) / float(n)
    amp[0] = mag[0] / float(n)
    if n % 2 == 0 and len(amp) > 1:
        amp[-1] = mag[-1] / float(n)
    return amp


def spektrum_energi_ternormalisasi(X: Sequence[Number], satu_sisi: bool = True) -> np.ndarray:
    """
    Menghitung distribusi energi spektral ternormalisasi (total energi bernilai 1).

    RUMUS MATEMATIS:
        E_norm[k] = |X[k]|^2 / sum_j |X[j]|^2

    Parameter:
        X: Koefisien Fourier kompleks.
        satu_sisi: Jika True, menghitung fraksi energi pada bin 0..N//2.

    Pengembalian:
        Array float64 energi ternormalisasi yang berjumlah 1.0 (atau 0 jika sinyal nol).
    """
    mag = spektrum_magnitudo(X, satu_sisi=satu_sisi)
    energi = mag ** 2
    total = float(np.sum(energi))
    if total <= 0.0:
        return np.zeros_like(energi)
    return energi / total


def spektrum_fase(
    X: Sequence[Number],
    satu_sisi: bool = True,
    ambang_magnitudo: float = 0.0,
) -> np.ndarray:
    """
    Menghitung spektrum fase phi[k] dalam radian pada rentang [-pi, pi].

    RUMUS MATEMATIS:
        phi[k] = atan2(Im(X[k]), Re(X[k]))

    Parameter:
        X: Koefisien Fourier kompleks sepanjang N.
        satu_sisi: Jika True, hanya mengembalikan bin 0..N//2.
        ambang_magnitudo: Ambang minimum |X[k]| agar fase tidak terpengaruh
            galat pembulatan mesin pada bin bernilai sangat kecil.

    Pengembalian:
        Array float64 sudut fase dalam satuan radian.
    """
    n = _validasi_sinyal_tidak_kosong(X, "X")
    arr = np.asarray(X, dtype=np.complex128)
    batas = (n // 2) + 1 if satu_sisi else n
    potongan = arr[:batas]
    fase = np.arctan2(potongan.imag, potongan.real)
    if ambang_magnitudo > 0.0:
        fase = np.where(np.abs(potongan) >= ambang_magnitudo, fase, 0.0)
    return fase


def ekstrak_puncak_frekuensi(
    freqs: Sequence[float],
    amps: Sequence[float],
    jumlah_puncak: int = 3,
    f_min: float = 50.0,
    f_max: float | None = None,
    jarak_min_hz: float = 40.0,
) -> List[Dict[str, float]]:
    """
    Mengekstrak puncak-puncak frekuensi lokal teratas (frekuensi dominan dan harmonik)
    dari spektrum amplitudo dengan jarak pemisahan minimum antar-puncak.

    Parameter:
        freqs: Array frekuensi bin (Hz).
        amps: Array amplitudo spektrum yang bersesuaian.
        jumlah_puncak: Jumlah maksimum puncak yang dikembalikan.
        f_min: Batas bawah frekuensi pencarian (Hz) untuk mengabaikan komponen DC.
        f_max: Batas atas frekuensi pencarian (Hz), opsional.
        jarak_min_hz: Jarak frekuensi minimum antar puncak agar puncak yang sama
            tidak terhitung berulang pada bin bertetangga.

    Pengembalian:
        Daftar kamus berisi 'bin', 'frekuensi_hz', 'amplitudo', dan 'rasio_dominan'.
    """
    if len(freqs) != len(amps) or len(freqs) == 0:
        raise ValueError("Array frekuensi dan amplitudo harus tidak kosong dan sama panjang.")

    f_arr = np.asarray(freqs, dtype=np.float64)
    a_arr = np.asarray(amps, dtype=np.float64)

    mask = f_arr >= f_min
    if f_max is not None:
        mask &= f_arr <= f_max

    kandidat: List[int] = []
    n_bin = len(a_arr)
    for idx in range(n_bin):
        if not mask[idx]:
            continue
        kiri_ok = idx == 0 or a_arr[idx] >= a_arr[idx - 1]
        kanan_ok = idx == n_bin - 1 or a_arr[idx] >= a_arr[idx + 1]
        if kiri_ok and kanan_ok and a_arr[idx] > 0.0:
            kandidat.append(idx)

    # Jika tidak ada maksimum lokal ketat, gunakan seluruh indeks pada rentang valid
    if not kandidat:
        kandidat = [int(i) for i in np.where(mask)[0]]

    kandidat.sort(key=lambda idx: float(a_arr[idx]), reverse=True)

    terpilih: List[Dict[str, float]] = []
    amp_maks = float(a_arr[kandidat[0]]) if kandidat else 0.0

    for idx in kandidat:
        f_k = float(f_arr[idx])
        if all(abs(f_k - item["frekuensi_hz"]) >= jarak_min_hz for item in terpilih):
            amp_k = float(a_arr[idx])
            terpilih.append(
                {
                    "bin": float(idx),
                    "frekuensi_hz": f_k,
                    "amplitudo": amp_k,
                    "rasio_dominan": (amp_k / amp_maks) if amp_maks > 0.0 else 0.0,
                }
            )
            if len(terpilih) >= jumlah_puncak:
                break
    return terpilih


def frekuensi_dominan(
    freqs: Sequence[float],
    amps: Sequence[float],
    f_min: float = 50.0,
    f_max: float | None = None,
) -> Tuple[float, float, int]:
    """
    Mengembalikan (frekuensi_hz, amplitudo, indeks_bin) dari puncak paling dominan.
    """
    puncak = ekstrak_puncak_frekuensi(
        freqs, amps, jumlah_puncak=1, f_min=f_min, f_max=f_max, jarak_min_hz=0.0
    )
    if not puncak:
        return 0.0, 0.0, 0
    utama = puncak[0]
    return utama["frekuensi_hz"], utama["amplitudo"], int(utama["bin"])


def verifikasi_parseval(
    x: Sequence[Number],
    X: Sequence[Number],
    tol: float = 1e-9,
) -> Dict[str, Union[float, bool]]:
    """
    Memverifikasi kesetaraan energi domain waktu dan domain frekuensi (Teorema Parseval).

    RUMUS MATEMATIS:
        E_waktu     = sum_{n=0}^{N-1} |x[n]|^2
        E_frekuensi = (1 / N) * sum_{k=0}^{N-1} |X[k]|^2
        E_waktu == E_frekuensi

    Parameter:
        x: Sinyal domain waktu sepanjang N.
        X: Koefisien DFT sepanjang N.
        tol: Toleransi selisih absolut maksimum.

    Pengembalian:
        Kamus berisi energi_waktu, energi_frekuensi, selisih_absolut, dan valid.
    """
    n = _validasi_sinyal_tidak_kosong(x, "x")
    if len(X) != n:
        raise ValueError("Panjang x dan X harus sama untuk verifikasi Parseval.")

    energi_waktu = sum(abs(complex(v)) ** 2 for v in x)
    energi_frekuensi = sum(abs(complex(v)) ** 2 for v in X) / float(n)
    selisih = abs(energi_waktu - energi_frekuensi)
    return {
        "energi_waktu": float(energi_waktu),
        "energi_frekuensi": float(energi_frekuensi),
        "selisih_absolut": float(selisih),
        "valid": bool(selisih <= tol * max(1.0, energi_waktu)),
    }


def verifikasi_simetri_konjugat(
    X: Sequence[Number],
    tol: float = 1e-9,
) -> Dict[str, Union[float, bool]]:
    """
    Memverifikasi sifat simetri konjugat koefisien DFT untuk sinyal masukan bernilai riil.

    RUMUS MATEMATIS:
        X[N - k] = conj(X[k]),   untuk k = 1, 2, ..., floor((N - 1) / 2)

    Parameter:
        X: Koefisien DFT sepanjang N.
        tol: Toleransi galat absolut maksimum.

    Pengembalian:
        Kamus berisi galat_maksimum dan valid.
    """
    n = _validasi_sinyal_tidak_kosong(X, "X")
    galat_maks = 0.0
    batas = (n - 1) // 2
    for k in range(1, batas + 1):
        selisih = abs(complex(X[n - k]) - complex(X[k]).conjugate())
        if selisih > galat_maks:
            galat_maks = selisih
    return {
        "galat_maksimum": float(galat_maks),
        "valid": bool(galat_maks <= tol),
    }


def baca_wav_mono(path: Union[Path, str]) -> Tuple[int, np.ndarray]:
    """
    Membaca berkas audio WAV PCM menjadi sinyal mono ternormalisasi pada rentang [-1, 1].

    Parameter:
        path: Lokasi berkas .wav.

    Pengembalian:
        Tuple (frekuensi_sampling_hz, array_sinyal_float64).
    """
    lokasi = Path(path)
    if not lokasi.is_file():
        raise FileNotFoundError(f"Berkas WAV tidak ditemukan: {lokasi}")

    with wave.open(str(lokasi), "rb") as berkas:
        fs = berkas.getframerate()
        kanal = berkas.getnchannels()
        lebar_sampel = berkas.getsampwidth()
        jumlah_frame = berkas.getnframes()
        mentah = berkas.readframes(jumlah_frame)

    if lebar_sampel == 2:
        data = np.frombuffer(mentah, dtype=np.int16).astype(np.float64) / 32768.0
    elif lebar_sampel == 1:
        data = (np.frombuffer(mentah, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif lebar_sampel == 4:
        data = np.frombuffer(mentah, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Format lebar sampel PCM {lebar_sampel} byte belum didukung.")

    if kanal > 1:
        data = data.reshape(-1, kanal).mean(axis=1)

    return int(fs), data


def ekstrak_segmen_aktif(
    sinyal: Sequence[float],
    panjang_segmen: int = 1024,
    hapus_dc: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Mengekstrak blok sampel berurutan sepanjang `panjang_segmen` yang memiliki
    total energi tertinggi secara langsung (tanpa perkalian kurva pembobot apa pun).

    RUMUS MATEMATIS:
        m* = argmax_m  sum_{n=m}^{m + N - 1} x[n]^2
        x_seg[j] = x[m* + j] - mean(x_seg)   (jika hapus_dc = True)

    Parameter:
        sinyal: Array sinyal audio 1D.
        panjang_segmen: Jumlah sampel N yang akan diambil.
        hapus_dc: Jika True, mengurangkan nilai rata-rata (komponen DC) segmen.

    Pengembalian:
        Tuple (array_segmen_sepanjang_N, indeks_mulai_m_bintang).
    """
    arr = np.asarray(sinyal, dtype=np.float64)
    total_sampel = len(arr)
    if total_sampel == 0:
        raise ValueError("Sinyal audio kosong.")
    if panjang_segmen <= 0:
        raise ValueError("Panjang segmen harus > 0.")

    if total_sampel <= panjang_segmen:
        segmen = np.zeros(panjang_segmen, dtype=np.float64)
        segmen[:total_sampel] = arr
        indeks_mulai = 0
    else:
        kuadrat = arr ** 2
        jumlah_kumulatif = np.concatenate(([0.0], np.cumsum(kuadrat)))
        energi_blok = jumlah_kumulatif[panjang_segmen:] - jumlah_kumulatif[:-panjang_segmen]
        indeks_mulai = int(np.argmax(energi_blok))
        segmen = arr[indeks_mulai : indeks_mulai + panjang_segmen].copy()

    if hapus_dc:
        segmen = segmen - float(np.mean(segmen))
    return segmen, indeks_mulai
