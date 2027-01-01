"""
===============================================================================
MODUL PEMBELAJARAN INTERAKTIF:
Simulasi Penghilangan Noise pada Sinyal Suara Menggunakan FFT
Berdasarkan Jurnal:
  Muhammad Satria Adhi, et al. (2019), "Simulasi Penghilangan Noise Pada Sinyal
  Suara Menggunakan Metode Fast Fourier Transform (FFT)", J. OF INISTA, 1(2).
===============================================================================

Tujuan Program:
  Membantu memahami secara bertahap mulai dari intuisi, matematika dasar,
  implementasi DFT & FFT (Cooley-Tukey Radix-2) dari nol (tanpa numpy.fft),
  hingga simulasi penuh penghilangan noise berbasis thresholding di domain
  frekuensi sebagaimana dijelaskan dalam jurnal.

Dependensi:
  - math & cmath (bawaan Python) -> untuk seluruh perhitungan inti DFT/FFT/IFFT
  - numpy & matplotlib (opsional) -> hanya untuk pembuatan array waktu & grafik
    (Jika matplotlib tidak terpasang, program tetap berjalan penuh di terminal).

Cara Menjalankan:
  python pembelajaran_fft_denoising.py
===============================================================================
"""

import cmath
import math
import random

# Cek apakah matplotlib tersedia untuk visualisasi grafik
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("[Info] matplotlib tidak ditemukan. Visualisasi grafik akan dilewati, "
          "namun seluruh simulasi dan perhitungan numerik tetap berjalan.\n")


# =============================================================================
# TAHAP 1: INTUISI & PEMBUATAN SINYAL SEDERHANA (DOMAIN WAKTU)
# =============================================================================
def buat_sinyal_waktu(frekuensi_list, amplitudo_list, fs=64, durasi=1.0,
                      noise_level=0.0, seed=42):
    """
    Membuat sinyal suara sintetis sebagai penjumlahan gelombang sinus:
        s(t) = sum( A_i * sin(2 * pi * f_i * t) ) + noise(t)

    Parameter:
        frekuensi_list : list frekuensi komponen sinyal dalam Hz
        amplitudo_list : list amplitudo masing-masing komponen
        fs             : sampling rate (jumlah sampel per detik)
        durasi         : durasi sinyal dalam detik
        noise_level    : besar simpangan baku noise acak (Gaussian)
    """
    random.seed(seed)
    N = int(fs * durasi)
    t = [n / fs for n in range(N)]
    sinyal = []

    for ti in t:
        nilai = 0.0
        for f, A in zip(frekuensi_list, amplitudo_list):
            nilai += A * math.sin(2.0 * math.pi * f * ti)
        if noise_level > 0:
            nilai += random.gauss(0.0, noise_level)
        sinyal.append(nilai)

    return t, sinyal


# =============================================================================
# TAHAP 2: DISCRETE FOURIER TRANSFORM (DFT) DARI NOL
# =============================================================================
def dft_dari_nol(sinyal, tampilkan_detail=False):
    """
    Implementasi langsung Discrete Fourier Transform (DFT) dari persamaan:
        X[k] = sum_{n=0}^{N-1} x[n] * e^(-j * 2 * pi * k * n / N)

    Catatan penting:
    Di jurnal (Persamaan 1), tertulis bentuk kontinu (Fourier Transform):
        S(f) = integral s(t) * e^(-j * 2 * pi * f * t) dt
    Karena komputer menyimpan audio sebagai sampel diskrit x[n], bentuk yang
    sebenarnya dihitung komputer adalah DFT di atas.

    Kompleksitas waktu: O(N^2) -> lambat untuk audio panjang!
    """
    N = len(sinyal)
    hasil = []

    for k in range(N):
        total = complex(0.0, 0.0)
        for n in range(N):
            sudut = -2.0 * math.pi * k * n / N
            # Rumus Euler: e^(j*theta) = cos(theta) + j*sin(theta)
            twiddle = complex(math.cos(sudut), math.sin(sudut))
            total += sinyal[n] * twiddle
        hasil.append(total)

        if tampilkan_detail and k < 4:
            print(f"  k={k}: Re={total.real:+.3f}, Im={total.imag:+.3f}, "
                  f"|X[{k}]|={abs(total):.3f}")

    return hasil


# =============================================================================
# TAHAP 3: FAST FOURIER TRANSFORM (FFT) RADIX-2 DARI NOL (COOLEY-TUKEY)
# =============================================================================
def pad_ke_pangkat_dua(sinyal):
    """Menambahkan nol (zero-padding) agar panjang sinyal N = 2^m."""
    N = len(sinyal)
    if N == 0:
        return []
    pangkat_dua = 1
    while pangkat_dua < N:
        pangkat_dua *= 2
    if pangkat_dua == N:
        return list(sinyal)
    return list(sinyal) + [0.0] * (pangkat_dua - N)


def fft_dari_nol(x):
    """
    Implementasi rekursif FFT Cooley-Tukey Radix-2 (Decimation-in-Time).
    Syarat: panjang x harus pangkat 2 (N = 2^m).

    Ide inti ("Divide and Conquer"):
      Pecah sinyal x menjadi indeks genap x_even dan ganjil x_odd:
        X[k]       = E[k] + W_N^k * O[k]
        X[k + N/2] = E[k] - W_N^k * O[k]
      dengan W_N^k = e^(-j * 2 * pi * k / N) disebut "twiddle factor".

    Kompleksitas waktu: O(N log2 N) -> jauh lebih cepat dari DFT O(N^2)!
    """
    N = len(x)
    if N <= 1:
        return [complex(val) for val in x]

    if N % 2 != 0:
        raise ValueError("Panjang sinyal untuk FFT Radix-2 harus pangkat 2.")

    # Pisahkan elemen genap dan ganjil
    genap = fft_dari_nol(x[0::2])
    ganjil = fft_dari_nol(x[1::2])

    hasil = [complex(0.0, 0.0)] * N
    setengah = N // 2
    for k in range(setengah):
        # Twiddle factor: e^(-j * 2 * pi * k / N)
        twiddle = cmath.exp(-2j * math.pi * k / N) * ganjil[k]
        # Operasi kupu-kupu (butterfly)
        hasil[k] = genap[k] + twiddle
        hasil[k + setengah] = genap[k] - twiddle

    return hasil


def ifft_dari_nol(X):
    """
    Implementasi Inverse FFT (IFFT) untuk mengembalikan sinyal dari domain
    frekuensi ke domain waktu.

    Trik matematis:
      IFFT(X) = (1 / N) * conjugate( FFT( conjugate(X) ) )
    Ini memungkinkan kita memakai ulang fungsi fft_dari_nol tanpa menulis ulang!
    """
    N = len(X)
    konjugat_X = [val.conjugate() for val in X]
    hasil_fft = fft_dari_nol(konjugat_X)
    return [(val.conjugate() / N) for val in hasil_fft]


# =============================================================================
# TAHAP 4: PIPELINE DENOISING SESUAI JURNAL (MEAN & THRESHOLDING)
# =============================================================================
def denoise_fft_jurnal(sinyal, faktor_threshold=1.0):
    """
    Menerapkan alur utama Gambar 2 pada jurnal:
      1. Hitung FFT dari sinyal input.
      2. Hitung magnitudo |X[k]| setiap komponen frekuensi.
      3. Hitung nilai rata-rata magnitudo dan nilai ambang batas (threshold).
         threshold = faktor_threshold * rata_rata(|X|)
      4. Hilangkan (nolkan) semua komponen frekuensi dengan |X[k]| < threshold.
      5. Lakukan Inverse FFT (IFFT) untuk memperoleh sinyal hasil filter.

    Mengembalikan dict berisi seluruh data antara agar mudah dipelajari.
    """
    N_asli = len(sinyal)
    sinyal_pad = pad_ke_pangkat_dua(sinyal)
    N = len(sinyal_pad)

    # Langkah 1: FFT
    spektrum = fft_dari_nol(sinyal_pad)

    # Langkah 2: Magnitudo
    magnitudo = [abs(c) for c in spektrum]

    # Langkah 3: Rata-rata & Threshold
    rata_rata = sum(magnitudo) / N
    threshold = faktor_threshold * rata_rata

    # Langkah 4: Filtering (nolkan yang di bawah threshold)
    spektrum_terfilter = [
        c if abs(c) >= threshold else complex(0.0, 0.0)
        for c in spektrum
    ]
    magnitudo_terfilter = [abs(c) for c in spektrum_terfilter]

    # Langkah 5: IFFT -> ambil bagian real & potong ke panjang asli
    sinyal_hasil = [c.real for c in ifft_dari_nol(spektrum_terfilter)[:N_asli]]

    return {
        "N": N,
        "spektrum_awal": spektrum,
        "magnitudo_awal": magnitudo,
        "rata_rata": rata_rata,
        "threshold": threshold,
        "spektrum_filter": spektrum_terfilter,
        "magnitudo_filter": magnitudo_terfilter,
        "sinyal_hasil": sinyal_hasil,
    }


def hitung_snr_db(sinyal_bersih, sinyal_uji):
    """
    Menghitung Signal-to-Noise Ratio (SNR) dalam desibel (dB):
        SNR = 10 * log10( sum(sinyal_bersih^2) / sum((sinyal_bersih - sinyal_uji)^2) )
    Semakin tinggi nilai SNR (dB), semakin dekat sinyal_uji dengan sinyal asli.
    """
    daya_sinyal = sum(s ** 2 for s in sinyal_bersih)
    daya_noise = sum((s - u) ** 2 for s, u in zip(sinyal_bersih, sinyal_uji))
    if daya_noise == 0:
        return float("inf")
    return 10.0 * math.log10(daya_sinyal / daya_noise)


# =============================================================================
# TAHAP 5: DEMONSTRASI & EKSPERIMEN BERTAHAP
# =============================================================================
def demo_1_perhitungan_kecil():
    print("=" * 70)
    print("TAHAP 1 & 2: PERHITUNGAN NUMERIK KECIL (DFT vs FFT)")
    print("=" * 70)
    # Contoh sangat kecil N = 8 sampel
    x = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    print(f"Sinyal uji (N={len(x)}): {x}")
    print("\nMenghitung DFT secara manual (4 bin pertama):")
    X_dft = dft_dari_nol(x, tampilkan_detail=True)

    print("\nMenghitung FFT Cooley-Tukey Radix-2 dari nol:")
    X_fft = fft_dari_nol(x)

    # Bandingkan selisih maksimum antara DFT dan FFT
    selisih_maks = max(abs(a - b) for a, b in zip(X_dft, X_fft))
    print(f"Selisih maksimum |DFT - FFT| = {selisih_maks:.2e}  (identik secara matematis!)")

    # Bukti rekonstruksi IFFT
    x_rekon = [c.real for c in ifft_dari_nol(X_fft)]
    err_rekon = max(abs(a - b) for a, b in zip(x, x_rekon))
    print(f"Error rekonstruksi IFFT     = {err_rekon:.2e}\n")


def demo_2_simulasi_denoising():
    print("=" * 70)
    print("TAHAP 3 & 4: SIMULASI DENOISING SINYAL SUARA (SESUAI JURNAL)")
    print("=" * 70)
    fs = 256        # 256 sampel/detik (pangkat 2 agar cepat & presisi)
    durasi = 1.0    # 1 detik

    # Sinyal "suara" bersih: gabungan dua frekuensi (5 Hz & 20 Hz)
    t, sinyal_bersih = buat_sinyal_waktu([5, 20], [1.0, 0.6], fs=fs, durasi=durasi, noise_level=0.0)
    # Tambahkan noise acak (seperti kipas angin / keramaian di jurnal)
    _, sinyal_noisy = buat_sinyal_waktu([5, 20], [1.0, 0.6], fs=fs, durasi=durasi, noise_level=0.5, seed=7)

    snr_sebelum = hitung_snr_db(sinyal_bersih, sinyal_noisy)
    print(f"Jumlah sampel N      : {len(sinyal_noisy)}")
    print(f"SNR sebelum filter   : {snr_sebelum:.2f} dB")

    # Jalankan eksperimen dengan beberapa nilai faktor threshold
    print("\nEksperimen pengaruh faktor threshold terhadap SNR:")
    print(f"{'Faktor':>8} | {'Threshold':>10} | {'Frekuensi Lolos':>16} | {'SNR Sesudah (dB)':>18}")
    print("-" * 62)

    hasil_terbaik = None
    snr_terbaik = -float("inf")
    faktor_terbaik = 1.0

    for faktor in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]:
        res = denoise_fft_jurnal(sinyal_noisy, faktor_threshold=faktor)
        lolos = sum(1 for m in res["magnitudo_filter"] if m > 0)
        snr_sesudah = hitung_snr_db(sinyal_bersih, res["sinyal_hasil"])
        print(f"{faktor:8.1f} | {res['threshold']:10.2f} | {lolos:16d} | {snr_sesudah:18.2f}")
        if snr_sesudah > snr_terbaik:
            snr_terbaik = snr_sesudah
            hasil_terbaik = res
            faktor_terbaik = faktor

    print(f"\n-> Faktor terbaik pada eksperimen ini: {faktor_terbaik} "
          f"(SNR meningkat dari {snr_sebelum:.2f} dB menjadi {snr_terbaik:.2f} dB)\n")

    # Visualisasi grafik jika matplotlib tersedia
    if HAS_MATPLOTLIB:
        N = hasil_terbaik["N"]
        freqs = [k * fs / N for k in range(N // 2)]  # hanya sisi frekuensi positif

        fig, axes = plt.subplots(3, 1, figsize=(10, 9))
        fig.suptitle(
            f"Simulasi Penghilangan Noise dengan FFT (Faktor Threshold = {faktor_terbaik})",
            fontsize=13, fontweight="bold"
        )

        # Panel 1: Domain Waktu Sebelum Filter
        axes[0].plot(t, sinyal_noisy, color="#c0392b", alpha=0.8, label="Sinyal + Noise")
        axes[0].plot(t, sinyal_bersih, color="#2c3e50", linestyle="--", linewidth=1.2, label="Sinyal Bersih (Asli)")
        axes[0].set_title(f"1. Domain Waktu - Sebelum Filter (SNR = {snr_sebelum:.2f} dB)")
        axes[0].set_xlabel("Waktu (detik)")
        axes[0].set_ylabel("Amplitudo")
        axes[0].legend(loc="upper right")
        axes[0].grid(True, alpha=0.3)

        # Panel 2: Domain Frekuensi (Spektrum & Threshold)
        axes[1].stem(freqs, hasil_terbaik["magnitudo_awal"][:N // 2],
                     linefmt="C0-", markerfmt="C0o", basefmt="k-", label="Magnitudo Awal")
        axes[1].axhline(hasil_terbaik["threshold"], color="#e74c3c", linestyle="--",
                        linewidth=1.8, label=f"Threshold = {hasil_terbaik['threshold']:.2f}")
        axes[1].set_title("2. Domain Frekuensi - Spektrum FFT & Garis Threshold")
        axes[1].set_xlabel("Frekuensi (Hz)")
        axes[1].set_ylabel("Magnitudo |X(f)|")
        axes[1].legend(loc="upper right")
        axes[1].grid(True, alpha=0.3)

        # Panel 3: Domain Waktu Sesudah Filter
        axes[2].plot(t, hasil_terbaik["sinyal_hasil"], color="#27ae60", linewidth=1.5, label="Sinyal Hasil Filter FFT")
        axes[2].plot(t, sinyal_bersih, color="#2c3e50", linestyle="--", linewidth=1.2, label="Sinyal Bersih (Asli)")
        axes[2].set_title(f"3. Domain Waktu - Sesudah Filter (SNR = {snr_terbaik:.2f} dB)")
        axes[2].set_xlabel("Waktu (detik)")
        axes[2].set_ylabel("Amplitudo")
        axes[2].legend(loc="upper right")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("hasil_simulasi_fft.png", dpi=150)
        print("[Info] Grafik berhasil disimpan sebagai 'hasil_simulasi_fft.png'.")
        plt.show()


if __name__ == "__main__":
    demo_1_perhitungan_kecil()
    demo_2_simulasi_denoising()
