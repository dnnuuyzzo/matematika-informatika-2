"""
Laboratorium Interaktif: Deret Fourier pada Sistem Pendengaran Manusia
Berdasarkan jurnal Tri Widjajanti (2006), diimplementasikan bertahap dari dasar.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Callable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


# ==============================================================================
# LEVEL 1: Fondasi Matematika (Representasi Sinyal & Integrasi Numerik)
# ==============================================================================

def trapz_integrate(y: np.ndarray, t: np.ndarray) -> float:
    """
    Menghitung integral tentu \int y(t) dt dengan aturan trapesium dari awal.
    Mengapa: Jurnal mendefinisikan galat kuadrat sebagai integral [p(t)-q(t)]^2 dt.
    """
    dt = np.diff(t)
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * dt))


def sine_wave(t: np.ndarray, a0: float, amp: float, freq: float, phase: float = 0.0) -> np.ndarray:
    """Model elementer gelombang tekanan udara: p(t) = A0 + A * sin(2*pi*f*t - phase)."""
    omega = 2.0 * math.pi * freq
    return a0 + amp * np.sin(omega * t - phase)


def sawtooth_zero_mean(t: np.ndarray, period: float, amp: float = 1.0) -> np.ndarray:
    """
    Gelombang gigi gergaji periodik pada [0, T) dengan rata-rata 0 (tekanan relatif).
    Bentuk ini memudahkan verifikasi koefisien Fourier pada contoh jurnal.
    """
    phase_in_period = np.mod(t, period) / period  # rentang [0, 1)
    return amp * (1.0 - 2.0 * phase_in_period)


# ==============================================================================
# LEVEL 2: Dekomposisi Deret Fourier dari Awal (Tanpa FFT Library)
# ==============================================================================

@dataclass
class FourierCoefficients:
    a0: float
    ak: np.ndarray  # panjang n
    bk: np.ndarray  # panjang n
    period: float


def compute_fourier_coeffs(
    signal_fn: Callable[[np.ndarray], np.ndarray],
    period: float,
    max_harmonic: int,
    samples_per_period: int = 2000,
) -> FourierCoefficients:
    """
    Menghitung koefisien Fourier a0, ak, bk pada satu periode [0, T] menggunakan
    ortogonalitas basis {1, cos(2*pi*k*t/T), sin(2*pi*k*t/T)}.
    """
    t = np.linspace(0.0, period, samples_per_period, endpoint=False)
    p_t = signal_fn(t)

    # Standar a0 = (1/T) * \int_0^T p(t) dt (rata-rata satu periode)
    a0 = (1.0 / period) * trapz_integrate(p_t, t)

    ak = np.zeros(max_harmonic, dtype=float)
    bk = np.zeros(max_harmonic, dtype=float)

    for k in range(1, max_harmonic + 1):
        w_k = 2.0 * math.pi * k / period
        cos_basis = np.cos(w_k * t)
        sin_basis = np.sin(w_k * t)

        # Faktor 2/T berasal dari norma kuadrat \int_0^T cos^2(...) dt = T/2
        ak[k - 1] = (2.0 / period) * trapz_integrate(p_t * cos_basis, t)
        bk[k - 1] = (2.0 / period) * trapz_integrate(p_t * sin_basis, t)

    return FourierCoefficients(a0=a0, ak=ak, bk=bk, period=period)


def reconstruct_fourier(t: np.ndarray, coeffs: FourierCoefficients, order: int | None = None) -> np.ndarray:
    """Merekonstruksi hampiran berhingga q(t) sampai harmonik ke-order."""
    n_max = len(coeffs.ak)
    n = n_max if order is None else min(order, n_max)

    q_t = np.full_like(t, coeffs.a0, dtype=float)
    for k in range(1, n + 1):
        w_k = 2.0 * math.pi * k / coeffs.period
        q_t += coeffs.ak[k - 1] * np.cos(w_k * t) + coeffs.bk[k - 1] * np.sin(w_k * t)
    return q_t


# ==============================================================================
# LEVEL 3: Model Pendengaran Manusia & Energi Galat Kuadrat Terkecil
# ==============================================================================

def max_audible_harmonic(fundamental_freq: float, max_hearing_freq: float = 20_000.0) -> int:
    """Menghitung n terbesar sehingga n * f0 <= 20.000 Hz (sesuai batas koklea)."""
    if fundamental_freq <= 0:
        raise ValueError("Frekuensi dasar harus positif.")
    return max(0, int(math.floor(max_hearing_freq / fundamental_freq)))


def error_energy(
    p_t: np.ndarray,
    q_t: np.ndarray,
    t: np.ndarray,
) -> Tuple[float, float]:
    """
    Mengembalikan:
    - energy: \int [p(t) - q(t)]^2 dt (energi galat pada selang waktu)
    - rel_energy: rasio energi galat terhadap energi sinyal asli \int p(t)^2 dt
    """
    err = p_t - q_t
    energy = trapz_integrate(err ** 2, t)
    p_energy = trapz_integrate(p_t ** 2, t)
    rel_energy = energy / p_energy if p_energy > 0 else 0.0
    return energy, rel_energy


# ==============================================================================
# LEVEL 4: Contoh Perhitungan Numerik, Eksperimen & Visualisasi
# ==============================================================================

def run_journal_example() -> None:
    """Reproduksi contoh jurnal: gigi gergaji f0 = 5000 Hz, T = 0.0002 s, batas 20 kHz."""
    f0 = 5000.0
    period = 1.0 / f0  # 0.0002 detik
    amp = 1.0
    n_hear = max_audible_harmonic(f0, 20_000.0)  # menghasilkan n = 4

    print("=== CONTOH NUMERIK JURNAL (SAW-TOOTH 5000 Hz) ===")
    print(f"Periode T = {period:.6f} s | Harmonik terdengar (<=20 kHz): n = {n_hear}")

    coeffs = compute_fourier_coeffs(
        signal_fn=lambda x: sawtooth_zero_mean(x, period, amp),
        period=period,
        max_harmonic=n_hear,
        samples_per_period=4000,
    )

    print(f"a0 = {coeffs.a0:.6f}")
    for k in range(1, n_hear + 1):
        analytic_bk = (2.0 * amp) / (math.pi * k)
        print(
            f"k={k} (f={k*f0:.0f} Hz): "
            f"ak={coeffs.ak[k-1]:+.5f}, bk_num={coeffs.bk[k-1]:+.5f}, bk_teori={analytic_bk:+.5f}"
        )

    # Evaluasi pada 2 periode penuh
    t = np.linspace(0.0, 2.0 * period, 2000)
    p_t = sawtooth_zero_mean(t, period, amp)

    orders: List[int] = [1, 2, 4, 15]
    coeffs_high = compute_fourier_coeffs(
        signal_fn=lambda x: sawtooth_zero_mean(x, period, amp),
        period=period,
        max_harmonic=15,
        samples_per_period=4000,
    )

    print("\n=== EKSPERIMEN GALAT KUADRAT TERKECIL (SEMAKIN BESAR N, SEMAKIN KECIL GALAT) ===")
    reconstructions = {}
    for m in orders:
        q_m = reconstruct_fourier(t, coeffs_high, order=m)
        e_abs, e_rel = error_energy(p_t, q_m, t)
        reconstructions[m] = q_m
        status = "TERDENGAR (<=20 kHz)" if m <= n_hear else "MELEBIHI BATAS 20 kHz"
        print(f"N={m:2d} | Energi Galat={e_abs:.6e} | Rasio={e_rel*100:6.2f}% | {status}")

    # Visualisasi
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(t * 1e3, p_t, label="p(t) asli (gigi gergaji)", color="black", linewidth=2)
    for m in [1, 4, 15]:
        axes[0].plot(t * 1e3, reconstructions[m], linestyle="--", label=f"q(t) N={m}")
    axes[0].set_ylabel("Amplitudo")
    axes[0].set_title("Hampiran Deret Fourier q(t) terhadap Gelombang Asli p(t)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    err_hearing = p_t - reconstructions[4]
    axes[1].plot(t * 1e3, err_hearing, color="crimson", label="e(t) = p(t) - q_4(t)")
    axes[1].set_xlabel("Waktu (ms)")
    axes[1].set_ylabel("Galat e(t)")
    axes[1].set_title("Galat Pendekatan pada Batas Pendengaran Manusia (n = 4, Fenomena Gibbs di tepi)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.show()


def run_low_pitch_experiment() -> None:
    """
    Eksperimen kecil: bagaimana jika frekuensi dasar lebih rendah (mis. 500 Hz)?
    Semakin rendah f0, semakin banyak harmonik yang muat di bawah 20.000 Hz -> suara lebih 'tajam'.
    """
    f0 = 500.0
    period = 1.0 / f0
    n_hear = max_audible_harmonic(f0, 20_000.0)  # n = 40
    coeffs = compute_fourier_coeffs(
        lambda x: sawtooth_zero_mean(x, period, 1.0),
        period=period,
        max_harmonic=n_hear,
        samples_per_period=2000,
    )
    t = np.linspace(0.0, period, 1000)
    p_t = sawtooth_zero_mean(t, period, 1.0)
    q_t = reconstruct_fourier(t, coeffs, order=n_hear)
    e_abs, e_rel = error_energy(p_t, q_t, t)

    print("\n=== EKSPERIMEN FREKUENSI RENDAH (f0 = 500 Hz) ===")
    print(f"Harmonik terdengar: n = {n_hear} | Rasio energi galat tersisa: {e_rel*100:.2f}% (E={e_abs:.3e})")


if __name__ == "__main__":
    run_journal_example()
    run_low_pitch_experiment()