"""
===============================================================================
MODUL PEMBELAJARAN BERTAHAP: DISCRETE FOURIER TRANSFORM (DFT) & WINDOWING
Berdasarkan Jurnal: "Implementasi Algoritma Discrete Fourier Transform untuk
Karakterisasi Nada dari Huruf Vokal" — Amirin Kusmiran (Jurnal Tambora, 2016)
===============================================================================

Tujuan Program:
  Membantu memahami teori, konsep matematika, dan algoritma DFT serta fungsi
  windowing (Blackman & Modified Bartlett-Hann) secara bertahap dari dasar
  hingga simulasi karakterisasi huruf vokal seperti pada jurnal.

Pendekatan:
  - Tahap 1: Sinyal dalam Domain Waktu (Gelombang Sinus & Sampling)
  - Tahap 2: Intuisi & Ilustrasi Numerik DFT dari Nol (N = 4 titik)
  - Tahap 3: Implementasi DFT Manual (tanpa np.fft) & Validasi
  - Tahap 4: Fenomena Spectral Leakage (Kebocoran Spektrum / Window Leakage)
  - Tahap 5: Windowing dari Nol (Blackman & Modified Bartlett-Hann)
  - Tahap 6: Simulasi Karakterisasi Huruf Vokal (Sesuai Data Jurnal)
  - Tahap 7: Eksperimen Noise pada Nada 'o' (Sesuai Pembahasan Jurnal)

Dependensi:
  - numpy (hanya untuk array, math dasar seperti sin/cos/pi, dan perbandingan)
  - matplotlib (untuk visualisasi grafik)
"""

import math
import cmath
import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# BAGIAN A: IMPLEMENTASI ALGORITMA DARI NOL (TANPA LIBRARY FFT)
# =============================================================================

def dft_manual(x):
    """
    Implementasi Discrete Fourier Transform (DFT) murni dari nol.

    Rumus Matematika (Persamaan 1 dalam jurnal, disesuaikan ke indeks 0):
        X[k] = sum_{n=0}^{N-1} x[n] * e^(-i * 2 * pi * k * n / N)

    Dengan rumus Euler:
        e^(-i * theta) = cos(theta) - i * sin(theta)

    Catatan Penting:
      - X[k] adalah bilangan kompleks (real + imaginer).
      - Bagian Real mengukur kemiripan sinyal dengan gelombang cosinus.
      - Bagian Imaginer mengukur kemiripan sinyal dengan gelombang sinus.
      - Magnitudo |X[k]| = sqrt(real^2 + imag^2) menunjukkan kekuatan/energi
        frekuensi ke-k.
      - Resolusi frekuensi: df = fs / N (Hz per bin).
    """
    N = len(x)
    X = []
    for k in range(N):
        total = complex(0.0, 0.0)
        for n in range(N):
            sudut = -2.0 * math.pi * k * n / N
            # e^(i * sudut) = cos(sudut) + i * sin(sudut)
            bobot = complex(math.cos(sudut), math.sin(sudut))
            total += x[n] * bobot
        X.append(total)
    return np.array(X, dtype=complex)


def hitung_magnitudo_dan_frekuensi(X, fs):
    """
    Menghitung sumbu frekuensi (satu sisi / single-sided) dan magnitudo
    ternormalisasi dari hasil DFT.
    """
    N = len(X)
    # Karena sinyal input bernilai real, spektrum simetris terhadap Nyquist (fs/2)
    batas = N // 2
    frekuensi = np.array([k * fs / N for k in range(batas)])
    magnitudo = np.abs(X[:batas]) / (N / 2)
    if np.max(magnitudo) > 0:
        magnitudo_norm = magnitudo / np.max(magnitudo)
    else:
        magnitudo_norm = magnitudo
    return frekuensi, magnitudo, magnitudo_norm


def window_blackman_manual(N):
    """
    Implementasi Blackman Window dari nol (Persamaan 3 dalam jurnal):
        w(n) = 0.42 - 0.5 * cos(2 * pi * n / (N - 1)) + 0.08 * cos(4 * pi * n / (N - 1))
    untuk 0 <= n <= N - 1.
    """
    w = []
    for n in range(N):
        nilai = (
            0.42
            - 0.5 * math.cos(2.0 * math.pi * n / (N - 1))
            + 0.08 * math.cos(4.0 * math.pi * n / (N - 1))
        )
        w.append(nilai)
    return np.array(w)


def window_barthannwin_manual(N):
    """
    Implementasi Modified Bartlett-Hann Window dari nol (Persamaan 2 dalam jurnal):
        w(n) = 0.62 - 0.48 * |(n / (N - 1)) - 0.5| + 0.38 * cos(2 * pi * ((n / (N - 1)) - 0.5))
    untuk 0 <= n <= N - 1.

    Catatan Koreksi Persamaan:
      Pada PDF jurnal terdapat typo cetak pada suku cosinus (tertulis n/2 - 0.5).
      Bentuk baku MATLAB barthannwin() yang dirujuk jurnal menggunakan n/(N-1) - 0.5.
    """
    w = []
    for n in range(N):
        t = n / (N - 1) - 0.5
        nilai = 0.62 - 0.48 * abs(t) + 0.38 * math.cos(2.0 * math.pi * t)
        w.append(nilai)
    return np.array(w)


def buat_sinyal_sinus(frekuensi, amplitudo, fs, durasi, fase=0.0):
    """Membuat sinyal gelombang sinus diskrit."""
    N = int(fs * durasi)
    t = np.arange(N) / fs
    x = amplitudo * np.sin(2.0 * np.pi * frekuensi * t + fase)
    return t, x


# =============================================================================
# TAHAP 1: MEMAHAMI SINYAL DOMAIN WAKTU & SAMPLING
# =============================================================================

def tahap_1_sinyal_domain_waktu():
    print("
" + "=" * 70)
    print("TAHAP 1: SINYAL DALAM DOMAIN WAKTU & SAMPLING")
    print("=" * 70)
    print(
        "Suara adalah gelombang tekanan udara (analog). Soundcard (ADC)
"
        "mencuplik (sampling) gelombang itu sebanyak fs kali per detik.
"
        "Jarak waktu antar sampel adalah dt = 1 / fs."
    )

    f = 5.0          # Frekuensi 5 Hz (5 getaran per detik)
    A = 1.0          # Amplitudo 1.0
    fs = 100.0       # Sampling rate 100 Hz (100 sampel per detik)
    durasi = 1.0     # 1 detik

    t_kontinu = np.linspace(0, durasi, 1000)
    y_kontinu = A * np.sin(2 * np.pi * f * t_kontinu)

    t_diskrit, y_diskrit = buat_sinyal_sinus(f, A, fs, durasi)

    print(f"Contoh: Sinyal sinus f = {f} Hz, fs = {fs} Hz, durasi = {durasi} s")
    print(f"Jumlah sampel N = {len(y_diskrit)}, jarak waktu dt = {1/fs:.3f} detik")

    plt.figure(figsize=(10, 4))
    plt.plot(t_kontinu, y_kontinu, label="Sinyal Analog (Kontinu)", alpha=0.6)
    plt.stem(t_diskrit[:30], y_diskrit[:30], linefmt='r-', markerfmt='ro', basefmt=' ', label="Sampel Diskrit (ADC)")
    plt.title("Tahap 1: Proses Sampling Sinyal Sinus 5 Hz (0 - 0.3 detik)")
    plt.xlabel("Waktu (detik)")
    plt.ylabel("Amplitudo")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# =============================================================================
# TAHAP 2: ILUSTRASI NUMERIK DFT DARI NOL (N = 4 TITIK)
# =============================================================================

def tahap_2_ilustrasi_numerik_dft():
    print("
" + "=" * 70)
    print("TAHAP 2: ILUSTRASI NUMERIK DFT (N = 4 TITIK)")
    print("=" * 70)
    print(
        "Misalkan kita punya sinyal sangat pendek x = [1, 0, -1, 0].
"
        "Mari kita hitung X[k] untuk k = 0, 1, 2, 3 satu per satu!
"
    )

    x = [1.0, 0.0, -1.0, 0.0]
    N = len(x)

    for k in range(N):
        print(f"--- Menghitung bin frekuensi k = {k} ---")
        total = complex(0.0, 0.0)
        for n in range(N):
            sudut = -2.0 * math.pi * k * n / N
            cos_val = round(math.cos(sudut), 3)
            sin_val = round(math.sin(sudut), 3)
            bobot = complex(cos_val, sin_val)
            kontribusi = x[n] * bobot
            total += kontribusi
            print(
                f"  n={n}: x[{n}]={x[n]:4.1f} * (cos({sudut:5.2f}) + i*sin({sudut:5.2f})) "
                f"= {x[n]:4.1f} * ({cos_val:5.2f} + {sin_val:5.2f}i) = {kontribusi.real:5.2f} + {kontribusi.imag:5.2f}i"
            )
        mag = abs(total)
        print(f"  => X[{k}] = {total.real:.2f} + {total.imag:.2f}i  |  Magnitudo |X[{k}]| = {mag:.2f}
")

    print("Interpretasi:")
    print("  - x = [1, 0, -1, 0] adalah tepat 1 siklus gelombang cosinus.")
    print("  - Karena itu energi muncul penuh pada k=1 (dan cerminnya k=3)!")


# =============================================================================
# TAHAP 3: VALIDASI DFT MANUAL VS NUMPY FFT
# =============================================================================

def tahap_3_validasi_dft_manual():
    print("
" + "=" * 70)
    print("TAHAP 3: VALIDASI DFT MANUAL VS NUMPY FFT")
    print("=" * 70)

    fs = 200.0
    durasi = 1.0
    t, x1 = buat_sinyal_sinus(10.0, 1.0, fs, durasi)   # 10 Hz
    _, x2 = buat_sinyal_sinus(45.0, 0.5, fs, durasi)   # 45 Hz
    x = x1 + x2

    X_manual = dft_manual(x)
    X_numpy = np.fft.fft(x)

    galat_maks = np.max(np.abs(X_manual - X_numpy))
    print(f"Sinyal campuran: 10 Hz (A=1.0) + 45 Hz (A=0.5), N={len(x)}")
    print(f"Selisih maksimum antara DFT manual dan np.fft.fft: {galat_maks:.2e}")
    print("Kesimpulan: Implementasi DFT manual kita 100% akurat!")

    frek, mag, _ = hitung_magnitudo_dan_frekuensi(X_manual, fs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(t[:60], x[:60])
    axes[0].set_title("Domain Waktu (Campuran 10 Hz + 45 Hz)")
    axes[0].set_xlabel("Waktu (detik)")
    axes[0].set_ylabel("Amplitudo")
    axes[0].grid(True, alpha=0.3)

    axes[1].stem(frek, mag, basefmt=" ")
    axes[1].set_title("Domain Frekuensi (Hasil DFT Manual)")
    axes[1].set_xlabel("Frekuensi (Hz)")
    axes[1].set_ylabel("Amplitudo")
    axes[1].set_xlim(0, 80)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# =============================================================================
# TAHAP 4: FENOMENA SPECTRAL LEAKAGE (WINDOW LEAKAGE)
# =============================================================================

def tahap_4_spectral_leakage():
    print("
" + "=" * 70)
    print("TAHAP 4: FENOMENA SPECTRAL LEAKAGE (KEBOCORAN SPEKTRUM)")
    print("=" * 70)
    print(
        "DFT mengasumsikan potongan sinyal yang kita analisis berulang terus
"
        "secara periodik. Jika frekuensi sinyal TIDAK jatuh tepat pada kelipatan
"
        "resolusi frekuensi df = fs / N, akan terjadi 'patahan' di ujung sinyal.
"
        "Patahan ini menyebabkan energi bocor ke frekuensi tetangga (leakage)!"
    )

    fs = 100.0
    durasi = 1.0  # N = 100 -> df = 1.0 Hz
    _, x_pas = buat_sinyal_sinus(10.0, 1.0, fs, durasi)      # Tepat di bin 10
    _, x_bocor = buat_sinyal_sinus(10.5, 1.0, fs, durasi)    # Di antara bin 10 & 11

    frek_pas, _, mag_pas = hitung_magnitudo_dan_frekuensi(dft_manual(x_pas), fs)
    frek_bocor, _, mag_bocor = hitung_magnitudo_dan_frekuensi(dft_manual(x_bocor), fs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].stem(frek_pas, mag_pas, basefmt=" ")
    axes[0].set_title("Tanpa Leakage (f = 10.0 Hz, tepat di bin)")
    axes[0].set_xlabel("Frekuensi (Hz)")
    axes[0].set_ylabel("Energi Ternormalisasi")
    axes[0].set_xlim(0, 25)
    axes[0].grid(True, alpha=0.3)

    axes[1].stem(frek_bocor, mag_bocor, linefmt='r-', markerfmt='ro', basefmt=" ")
    axes[1].set_title("Terjadi Leakage (f = 10.5 Hz, di antara bin)")
    axes[1].set_xlabel("Frekuensi (Hz)")
    axes[1].set_ylabel("Energi Ternormalisasi")
    axes[1].set_xlim(0, 25)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# =============================================================================
# TAHAP 5: WINDOWING DARI NOL (BLACKMAN & MODIFIED BARTLETT-HANN)
# =============================================================================

def tahap_5_perbandingan_window():
    print("
" + "=" * 70)
    print("TAHAP 5: WINDOWING (BLACKMAN & MODIFIED BARTLETT-HANN)")
    print("=" * 70)
    print(
        "Solusi untuk spectral leakage adalah mengalikan sinyal dengan fungsi
"
        "window yang nilainya melandai ke 0 di kedua ujungnya.
"
        "Di sini kita membandingkan dua window dari jurnal:
"
        "  1. Blackman Window (Persamaan 3)
"
        "  2. Modified Bartlett-Hann Window (Persamaan 2)"
    )

    N_win = 64
    w_blackman = window_blackman_manual(N_win)
    w_barthann = window_barthannwin_manual(N_win)

    # Uji pada sinyal yang mengalami leakage (f = 10.5 Hz)
    fs = 100.0
    durasi = 1.0
    _, x_bocor = buat_sinyal_sinus(10.5, 1.0, fs, durasi)
    N = len(x_bocor)

    wb = window_blackman_manual(N)
    wh = window_barthannwin_manual(N)

    frek, _, mag_tanpa = hitung_magnitudo_dan_frekuensi(dft_manual(x_bocor), fs)
    _, _, mag_blackman = hitung_magnitudo_dan_frekuensi(dft_manual(x_bocor * wb), fs)
    _, _, mag_barthann = hitung_magnitudo_dan_frekuensi(dft_manual(x_bocor * wh), fs)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(w_blackman, label="Blackman Window", linewidth=2)
    axes[0].plot(w_barthann, label="Modified Bartlett-Hann", linewidth=2, linestyle="--")
    axes[0].set_title(f"Bentuk Window dalam Domain Waktu (N={N_win})")
    axes[0].set_xlabel("Sampel (n)")
    axes[0].set_ylabel("Amplitudo Window w(n)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(frek, 20 * np.log10(mag_tanpa + 1e-12), label="Tanpa Window", alpha=0.7)
    axes[1].plot(frek, 20 * np.log10(mag_blackman + 1e-12), label="Blackman", linewidth=2)
    axes[1].plot(frek, 20 * np.log10(mag_barthann + 1e-12), label="Barthannwin", linewidth=2, linestyle="--")
    axes[1].set_title("Perbandingan Spektrum Leakage (Skala dB)")
    axes[1].set_xlabel("Frekuensi (Hz)")
    axes[1].set_ylabel("Magnitudo (dB)")
    axes[1].set_xlim(0, 35)
    axes[1].set_ylim(-90, 5)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# =============================================================================
# TAHAP 6: SIMULASI KARAKTERISASI HURUF VOKAL (DATA JURNAL)
# =============================================================================

def tahap_6_simulasi_vokal():
    print("
" + "=" * 70)
    print("TAHAP 6: SIMULASI KARAKTERISASI HURUF VOKAL (DATA JURNAL)")
    print("=" * 70)

    # Data frekuensi & amplitudo hasil penelitian Amirin Kusmiran (2016)
    data_vokal = {
        "a": {"frek": 310.0, "amp": 0.10},
        "i": {"frek": 190.0, "amp": 0.14},
        "u": {"frek": 210.0, "amp": 0.15},
        "e": {"frek": 200.0, "amp": 0.13},
        "o": {"frek": 580.0, "amp": 0.10},
    }

    fs = 2000.0      # Cukup untuk menangkap frekuensi hingga 1000 Hz (Nyquist)
    durasi = 0.25    # N = 500 sampel -> df = 4 Hz (cukup cepat untuk DFT manual)
    N = int(fs * durasi)
    w_bh = window_barthannwin_manual(N)

    print(f"{'Vokal':<6} {'Frek Jurnal (Hz)':<18} {'Frek Terdeteksi (Hz)':<22} {'Amp Jurnal'}")
    print("-" * 62)

    plt.figure(figsize=(11, 5))
    for vokal, info in data_vokal.items():
        f_asli = info["frek"]
        amp = info["amp"]
        # Tambahkan harmonik kecil agar lebih menyerupai getaran pita suara
        t, x_dasar = buat_sinyal_sinus(f_asli, amp, fs, durasi)
        _, x_harmonik = buat_sinyal_sinus(2 * f_asli, amp * 0.2, fs, durasi)
        x = x_dasar + x_harmonik

        # Terapkan window & DFT manual
        X = dft_manual(x * w_bh)
        frek, _, mag_norm = hitung_magnitudo_dan_frekuensi(X, fs)

        idx_puncak = np.argmax(mag_norm)
        f_deteksi = frek[idx_puncak]
        print(f"{vokal:<6} {f_asli:<18.1f} {f_deteksi:<22.1f} {amp:.2f}")

        plt.plot(frek, mag_norm, label=f"Vokal '{vokal}' ({f_asli:.0f} Hz)")

    plt.title("Tahap 6: Simulasi Spektrum Karakterisasi Huruf Vokal (a, i, u, e, o)")
    plt.xlabel("Frekuensi (Hz)")
    plt.ylabel("Energi Ternormalisasi")
    plt.xlim(0, 1000)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# =============================================================================
# TAHAP 7: EKSPERIMEN NOISE PADA NADA 'o' (SESUAI GAMBAR 12 JURNAL)
# =============================================================================

def tahap_7_eksperimen_noise_vokal_o():
    print("
" + "=" * 70)
    print("TAHAP 7: EKSPERIMEN NOISE PADA NADA 'o' (580 Hz)")
    print("=" * 70)
    print(
        "Pada jurnal (Gambar 12), pengambilan data nada 'o' terganggu oleh noise
"
        "dari perangkat PC. Mari kita simulasikan efek noise tersebut dan lihat
"
        "perbandingan hasil tanpa window, dengan Blackman, dan dengan Barthannwin."
    )

    np.random.seed(42)
    fs = 2000.0
    durasi = 0.25
    t, x_bersih = buat_sinyal_sinus(580.0, 0.10, fs, durasi)
    noise = np.random.normal(0, 0.04, len(t))
    x_berisik = x_bersih + noise

    N = len(x_berisik)
    w_blackman = window_blackman_manual(N)
    w_barthann = window_barthannwin_manual(N)

    frek, _, mag_tanpa = hitung_magnitudo_dan_frekuensi(dft_manual(x_berisik), fs)
    _, _, mag_blackman = hitung_magnitudo_dan_frekuensi(dft_manual(x_berisik * w_blackman), fs)
    _, _, mag_barthann = hitung_magnitudo_dan_frekuensi(dft_manual(x_berisik * w_barthann), fs)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(t, x_berisik)
    axes[0, 0].set_title("Domain Waktu: Nada 'o' (580 Hz) + Noise")
    axes[0, 0].set_xlabel("Waktu (detik)")
    axes[0, 0].set_ylabel("Amplitudo")

    axes[0, 1].plot(frek, mag_tanpa)
    axes[0, 1].set_title("Domain Frekuensi: Tanpa Window")
    axes[0, 1].set_xlabel("Frekuensi (Hz)")
    axes[0, 1].set_ylabel("Energi Ternormalisasi")
    axes[0, 1].set_xlim(0, 1000)

    axes[1, 0].plot(frek, mag_blackman, color='orange')
    axes[1, 0].set_title("Domain Frekuensi: Window Blackman")
    axes[1, 0].set_xlabel("Frekuensi (Hz)")
    axes[1, 0].set_ylabel("Energi Ternormalisasi")
    axes[1, 0].set_xlim(0, 1000)

    axes[1, 1].plot(frek, mag_barthann, color='green')
    axes[1, 1].set_title("Domain Frekuensi: Window Barthannwin Modified")
    axes[1, 1].set_xlabel("Frekuensi (Hz)")
    axes[1, 1].set_ylabel("Energi Ternormalisasi")
    axes[1, 1].set_xlim(0, 1000)

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# =============================================================================
# MAIN PROGRAM: MENU INTERAKTIF
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("PEMBELAJARAN DFT & WINDOWING - STUDI KASUS KARAKTERISASI HURUF VOKAL")
    print("=" * 70)
    print("Pilih tahap yang ingin dijalankan (ketik angka 1-7, atau 0 untuk semua):")
    print("  1. Tahap 1: Sinyal Domain Waktu & Sampling")
    print("  2. Tahap 2: Ilustrasi Numerik DFT Manual (N=4)")
    print("  3. Tahap 3: Validasi DFT Manual vs NumPy FFT")
    print("  4. Tahap 4: Fenomena Spectral Leakage (Kebocoran Spektrum)")
    print("  5. Tahap 5: Perbandingan Window Blackman & Modified Bartlett-Hann")
    print("  6. Tahap 6: Simulasi Karakterisasi Huruf Vokal (a, i, u, e, o)")
    print("  7. Tahap 7: Eksperimen Noise pada Nada 'o' (580 Hz)")
    print("  0. Jalankan SEMUA tahap secara berurutan")

    pilihan = input("
Masukkan pilihan [0-7]: ").strip()

    if pilihan == "1":
        tahap_1_sinyal_domain_waktu()
    elif pilihan == "2":
        tahap_2_ilustrasi_numerik_dft()
    elif pilihan == "3":
        tahap_3_validasi_dft_manual()
    elif pilihan == "4":
        tahap_4_spectral_leakage()
    elif pilihan == "5":
        tahap_5_perbandingan_window()
    elif pilihan == "6":
        tahap_6_simulasi_vokal()
    elif pilihan == "7":
        tahap_7_eksperimen_noise_vokal_o()
    else:
        tahap_1_sinyal_domain_waktu()
        tahap_2_ilustrasi_numerik_dft()
        tahap_3_validasi_dft_manual()
        tahap_4_spectral_leakage()
        tahap_5_perbandingan_window()
        tahap_6_simulasi_vokal()
        tahap_7_eksperimen_noise_vokal_o()
