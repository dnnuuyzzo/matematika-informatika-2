"""
Replikasi Penelitian:
"Penerapan Deret Fourier pada Sistem Pendengaran Manusia"
Penulis: Tri Widjajanti (2006)
Jurnal: Natural, Vol. 5 No. 2, Oktober 2006, ISSN: 1412-1328

Deskripsi:
Program ini mereplikasi pemodelan gelombang suara gigi gergaji (sawtooth wave) p(t)
yang masuk ke telinga manusia dan diaproksimasi menjadi Deret Fourier berhingga q(t)
dalam rentang pendengaran manusia (20 Hz - 20.000 Hz) menggunakan pendekatan kuadrat
terkecil (least squares approximation).

Catatan Penting (Replikasi & Verifikasi Matematis):
- Pada jurnal asli (hal. 11-12), terdapat beberapa typo cetak/penulisan rumus:
  1) Fungsi gigi gergaji: tertulis 2A/T(1/2 - t) yang secara matematis merujuk pada
     p(t) = (2A/T) * (T/2 - t) agar bernilai +A saat t=0 dan -A saat t=T.
  2) Koefisien Fourier b_k: pada jurnal tertulis faktor 2A/T (typo cetak dari 2A/pi).
  Program ini menggunakan bentuk matematis eksak (2A/pi) dan menyertakan perbandingan
  energi galat (Integral Squared Error) serta analisis harmonik k=1..4.
"""

from dataclasses import dataclass
from typing import Tuple, List
import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt


@dataclass
class HearingConfig:
    """Konfigurasi parameter simulasi sesuai contoh kasus pada jurnal."""
    f0: float = 5000.0          # Frekuensi dasar (cps / Hz)
    amplitude: float = 1.0      # Amplitudo maksimum A
    a0_atm: float = 0.0         # Tekanan atmosfer normal A0
    f_min_audible: float = 20.0     # Batas bawah pendengaran manusia (Hz)
    f_max_audible: float = 20000.0  # Batas atas pendengaran manusia (Hz)
    num_samples: int = 2000     # Jumlah titik sampel per periode untuk visualisasi
    num_periods: int = 3        # Jumlah periode yang ditampilkan

    @property
    def period(self) -> float:
        """Periode T = 1 / f0 (detik)."""
        return 1.0 / self.f0

    @property
    def max_harmonic(self) -> int:
        """Bilangan bulat terbesar n sedemikian hingga n/T <= 20.000 cps."""
        return int(np.floor(self.f_max_audible * self.period))


def sawtooth_wave(t: np.ndarray | float, A: float, T: float, A0: float = 0.0) -> np.ndarray | float:
    """
    Model gelombang suara asli p(t) berbentuk gigi gergaji (periodik dengan periode T).
    Pada interval [0, T): p(t) = A0 + (2A/T) * (T/2 - t)
    Bernilai +A saat t = 0 dan mendekati -A saat t -> T.
    """
    t_mod = np.mod(t, T)
    return A0 + (2.0 * A / T) * (T / 2.0 - t_mod)


def compute_fourier_coefficients(
    k: int, A: float, T: float, A0: float = 0.0
) -> Tuple[float, float, float]:
    """
    Menghitung koefisien Deret Fourier secara numerik menggunakan integrasi quad
    (mereplikasi persamaan integral pada jurnal):
      a0 = (2/T) * integral_0^T p(t) dt
      ak = (2/T) * integral_0^T p(t) * cos(2*k*pi*t/T) dt
      bk = (2/T) * integral_0^T p(t) * sin(2*k*pi*t/T) dt
    """
    a0, _ = quad(lambda t: sawtooth_wave(t, A, T, A0), 0.0, T)
    a0 *= (2.0 / T)

    if k == 0:
        return a0, 0.0, 0.0

    ak, _ = quad(lambda t: sawtooth_wave(t, A, T, A0) * np.cos(2.0 * k * np.pi * t / T), 0.0, T)
    ak *= (2.0 / T)

    bk, _ = quad(lambda t: sawtooth_wave(t, A, T, A0) * np.sin(2.0 * k * np.pi * t / T), 0.0, T)
    bk *= (2.0 / T)

    return a0, ak, bk


def analytical_bk(k: int, A: float) -> float:
    """Nilai analitis eksak b_k untuk gelombang gigi gergaji: 2A / (k * pi)."""
    return (2.0 * A) / (k * np.pi)


def fourier_approximation(
    t: np.ndarray | float, config: HearingConfig, n_harmonics: int
) -> np.ndarray | float:
    """
    Menghitung hampiran kuadrat terkecil q(t) berupa Deret Fourier berhingga
    hingga harmonik ke-n_harmonics.
    """
    T = config.period
    A = config.amplitude
    A0 = config.a0_atm

    a0, _, _ = compute_fourier_coefficients(0, A, T, A0)
    q = np.full_like(t, a0 / 2.0, dtype=float) if isinstance(t, np.ndarray) else (a0 / 2.0)

    for k in range(1, n_harmonics + 1):
        _, ak, bk = compute_fourier_coefficients(k, A, T, A0)
        omega_k = 2.0 * k * np.pi / T
        q = q + ak * np.cos(omega_k * t) + bk * np.sin(omega_k * t)

    return q


def compute_error_metrics(config: HearingConfig, n_harmonics: int) -> Tuple[float, float, float]:
    """
    Evaluasi galat e(t) = p(t) - q(t) pada satu periode [0, T]:
    1. ISE (Integral Squared Error) = integral_0^T [p(t) - q(t)]^2 dt  (Persamaan 5 jurnal)
    2. MSE (Mean Squared Error) = ISE / T
    3. RMSE (Root Mean Squared Error) = sqrt(MSE)
    """
    T = config.period
    A = config.amplitude
    A0 = config.a0_atm

    def squared_error(t: float) -> float:
        p_val = sawtooth_wave(t, A, T, A0)
        q_val = fourier_approximation(t, config, n_harmonics)
        return float((p_val - q_val) ** 2)

    ise, _ = quad(squared_error, 0.0, T, limit=200)
    mse = ise / T
    rmse = np.sqrt(mse)
    return ise, mse, rmse


def plot_results(config: HearingConfig, save_path: str = "replikasi_deret_fourier.png") -> None:
    """Membuat visualisasi p(t), q(t), galat e(t), dan penurunan energi galat."""
    T = config.period
    n = config.max_harmonic
    t = np.linspace(0.0, config.num_periods * T, config.num_samples * config.num_periods, endpoint=False)

    p_t = sawtooth_wave(t, config.amplitude, T, config.a0_atm)
    q_t = fourier_approximation(t, config, n)
    e_t = p_t - q_t

    # Hitung konvergensi ISE untuk k = 1..10
    ks = list(range(1, 11))
    ises = [compute_error_metrics(config, k)[0] for k in ks]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)

    # Plot 1: Gelombang asli p(t) vs Hampiran q(t)
    t_ms = t * 1e3  # konversi detik ke milidetik agar mudah dibaca
    axes[0].plot(t_ms, p_t, label="p(t) Gelombang Asli (Gigi Gergaji)", color="black", linestyle="--", linewidth=1.6)
    axes[0].plot(t_ms, q_t, label=f"q(t) Hampiran Fourier (n={n}, f_max={n*config.f0:.0f} Hz)", color="#1f77b4", linewidth=2.0)
    axes[0].set_title("Perbandingan Gelombang Suara Asli p(t) dan Hampiran Telinga q(t)")
    axes[0].set_xlabel("Waktu t (ms)")
    axes[0].set_ylabel("Amplitudo / Tekanan")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Galat e(t) = p(t) - q(t)
    axes[1].plot(t_ms, e_t, label="e(t) = p(t) - q(t)", color="#d62728", linewidth=1.2)
    axes[1].axhline(0, color="gray", linestyle=":", linewidth=1.0)
    axes[1].set_title(f"Gelombang Galat e(t) untuk n={n} Harmonik")
    axes[1].set_xlabel("Waktu t (ms)")
    axes[1].set_ylabel("Galat")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    # Plot 3: Energi Galat (ISE) terhadap jumlah harmonik n
    axes[2].plot(ks, ises, marker="o", color="#2ca02c", linewidth=2.0, label="ISE = ∫[p(t)-q(t)]² dt")
    axes[2].axvline(n, color="#ff7f0e", linestyle="--", label=f"Batas Telinga (n={n}, 20.000 Hz)")
    axes[2].set_title("Penurunan Energi Galat Kuadrat (ISE) terhadap Jumlah Harmonik n")
    axes[2].set_xlabel("Jumlah Harmonik (n)")
    axes[2].set_ylabel("Energi Galat (ISE)")
    axes[2].set_xticks(ks)
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.3)

    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Visualisasi disimpan ke: {save_path}")


def run_experiment() -> None:
    """Menjalankan seluruh tahapan eksperimen replikasi jurnal."""
    config = HearingConfig()
    T = config.period
    n_max = config.max_harmonic

    print("=" * 65)
    print("REPLIKASI PENELITIAN: DERET FOURIER PADA SISTEM PENDENGARAN")
    print("=" * 65)
    print(f"Frekuensi dasar (f0)      : {config.f0:.1f} cps (Hz)")
    print(f"Periode (T = 1/f0)        : {T:.6f} detik")
    print(f"Amplitudo (A)             : {config.amplitude:.2f}")
    print(f"Tekanan atmosfer (A0)     : {config.a0_atm:.2f}")
    print(f"Rentang pendengaran       : {config.f_min_audible:.0f} - {config.f_max_audible:.0f} cps")
    print(f"Batas harmonik (n_max)    : {n_max} (f_n = {n_max / T:.0f} cps)")
    print("-" * 65)

    # 1. Perhitungan Koefisien Fourier
    a0, _, _ = compute_fourier_coefficients(0, config.amplitude, T, config.a0_atm)
    print(f"Koefisien a0 (numerik)    : {a0:.6e}")
    print("\nTabel Koefisien Fourier (k = 1 s.d. n_max):")
    print(f"{'k':<4} {'f_k (Hz)':<12} {'a_k (num)':<14} {'b_k (num)':<14} {'b_k (analitis)':<14}")
    for k in range(1, n_max + 1):
        fk = k / T
        _, ak, bk_num = compute_fourier_coefficients(k, config.amplitude, T, config.a0_atm)
        bk_ana = analytical_bk(k, config.amplitude)
        print(f"{k:<4} {fk:<12.1f} {ak:<14.6e} {bk_num:<14.6f} {bk_ana:<14.6f}")

    # 2. Evaluasi Energi Galat (Kuadrat Terkecil)
    ise, mse, rmse = compute_error_metrics(config, n_max)
    print("-" * 65)
    print(f"Evaluasi Galat pada n = {n_max} (20.000 Hz):")
    print(f"  ISE (Integral [p-q]^2 dt) : {ise:.6e}")
    print(f"  MSE (ISE / T)             : {mse:.6f}")
    print(f"  RMSE                      : {rmse:.6f}")
    print("=" * 65)

    # 3. Simpan Visualisasi
    plot_results(config, "replikasi_deret_fourier.png")


if __name__ == "__main__":
    run_experiment()
