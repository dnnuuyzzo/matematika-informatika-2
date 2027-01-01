"""
Perbandingan Kinerja dan Akurasi Radix-2 FFT Mandiri vs Pustaka NumPy dan SciPy.

Skrip ini membandingkan tiga implementasi Cooley-Tukey Radix-2 FFT mandiri dari
library internal (`fft_radix2_recursive`, `fft_radix2_iterative`, dan
`fft_radix2_vectorized`) melawan `numpy.fft.fft` dan `scipy.fft.fft` pada
ukuran sinyal N in {256, 1024, 4096, 16384, 65536}, serta memverifikasi
kesetaraan penuh alur penghilangan noise sinyal ucapan nyata antara FFT/IFFT
mandiri dan `numpy.fft.fft`/`numpy.fft.ifft`.

RUMUS MATEMATIS YANG DIVERIFIKASI:
1. Kesetaraan Numerik Forward FFT:
   galat_maks = max_{0 <= k < N} |X_mandiri[k] - X_pustaka[k]| < 1e-10
2. Kesetaraan Numerik Pipeline Denoising Audio (N = 65536):
   max_{0 <= n < N} |x_hat_mandiri[n] - x_hat_numpy[n]| < 1e-10
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import time
from typing import Callable, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import fft as scipy_fft

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LIB_DIR = BASE_DIR / "lib"
OUTPUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"

DAFTAR_N = [256, 1024, 4096, 16384, 65536]


def muat_library_fft():
    """Memuat modul LIBRARY - (Fast Fourier Transform) Math Library.py."""
    path_lib = LIB_DIR / "LIBRARY - (Fast Fourier Transform) Math Library.py"
    spec = importlib.util.spec_from_file_location("fft_math_lib", path_lib)
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuat library FFT dari {path_lib}")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def ukur_waktu_ms(fungsi: Callable, argumen, ulangan: int) -> float:
    """Mengukur waktu eksekusi rata-rata dalam milidetik."""
    mulai = time.perf_counter()
    for _ in range(ulangan):
        fungsi(argumen)
    selesai = time.perf_counter()
    return ((selesai - mulai) / float(ulangan)) * 1000.0


def konfigurasi_gaya_plot() -> None:
    """Menyetel gaya visual grafik Matplotlib agar bersih dan konsisten."""
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.0,
            "axes.edgecolor": "#334155",
            "grid.color": "#cbd5e1",
            "grid.linestyle": "--",
            "grid.alpha": 0.75,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
        }
    )


def verifikasi_kesetaraan_denoising_audio(fft_lib) -> float:
    """
    Membandingkan hasil denoising sinyal ucapan nyata (N = 65536) antara
    pipeline FFT/IFFT mandiri dan pipeline referensi numpy.fft.fft/ifft.
    """
    path_audio = DATA_DIR / "AUDIO - (Fast Fourier Transform) Ucapan Bersih.wav"
    fs, penuh = fft_lib.baca_wav_mono(path_audio)
    segmen, _ = fft_lib.ekstrak_segmen_energi_tertinggi(penuh, panjang=65536)
    rng = np.random.default_rng(42)
    berderau = segmen + 0.05 * rng.standard_normal(len(segmen))

    gamma = 1.35
    hasil_mandiri = fft_lib.denoise_spektral_fft(
        berderau, faktor_gamma=gamma, mode="hard", metode_fft="vectorized"
    )["sinyal_bersih"]

    # Pipeline pembanding menggunakan numpy.fft.fft dan numpy.fft.ifft
    X_np = np.fft.fft(berderau)
    ambang_np = gamma * float(np.mean(np.abs(X_np)))
    X_np_fil = np.where(np.abs(X_np) >= ambang_np, X_np, 0.0 + 0.0j)
    hasil_numpy = np.fft.ifft(X_np_fil).real

    galat_waveform = float(np.max(np.abs(hasil_mandiri - hasil_numpy)))
    snr_mandiri = fft_lib.hitung_snr_db(segmen, hasil_mandiri)
    snr_numpy = fft_lib.hitung_snr_db(segmen, hasil_numpy)
    print(
        f"\n[VERIFIKASI DENOISING AUDIO N=65536, f_s={fs} Hz]\n"
        f"  SNR Mandiri = {snr_mandiri:.6f} dB | SNR NumPy = {snr_numpy:.6f} dB | "
        f"max |x_hat_mandiri - x_hat_numpy| = {galat_waveform:.3e}"
    )
    if galat_waveform >= 1e-10:
        raise AssertionError(f"Perbedaan waveform denoising terlalu besar: {galat_waveform:.3e}")
    return galat_waveform


def main() -> None:
    """Menjalankan benchmark komparatif seluruh varian FFT mandiri vs NumPy & SciPy."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    konfigurasi_gaya_plot()

    fft_lib = muat_library_fft()
    rng = np.random.default_rng(2026)
    hasil_tabel: List[Dict[str, float]] = []

    print("=" * 108)
    print("PERBANDINGAN RADIX-2 FFT MANDIRI (REKURSIF, ITERATIF, VEKTORISASI) VS NUMPY.FFT & SCIPY.FFT")
    print("=" * 108)
    print(
        f"{'N':>6} | {'Rec (ms)':>10} | {'Itr (ms)':>10} | {'Vec (ms)':>10} | "
        f"{'NumPy (ms)':>10} | {'SciPy (ms)':>10} | {'Err Vec-NP':>11} | {'Err Itr-SP':>11}"
    )
    print("-" * 108)

    for n in DAFTAR_N:
        x_np = rng.standard_normal(n)
        x_list = x_np.tolist()

        # Hitung koefisien untuk validasi kesetaraan matematis
        X_rec = np.asarray(fft_lib.fft_radix2_recursive(x_list), dtype=np.complex128)
        X_itr = np.asarray(fft_lib.fft_radix2_iterative(x_list), dtype=np.complex128)
        X_vec = fft_lib.fft_radix2_vectorized(x_np)
        X_np = np.fft.fft(x_np)
        X_sp = scipy_fft.fft(x_np)

        err_rec_np = float(np.max(np.abs(X_rec - X_np)))
        err_itr_sp = float(np.max(np.abs(X_itr - X_sp)))
        err_vec_np = float(np.max(np.abs(X_vec - X_np)))

        if max(err_rec_np, err_itr_sp, err_vec_np) >= 1e-10:
            raise AssertionError(
                f"Galat FFT melebihi batas 1e-10 pada N={n}: "
                f"rec={err_rec_np:.2e}, itr={err_itr_sp:.2e}, vec={err_vec_np:.2e}"
            )

        ul_py = 3 if n <= 4096 else 1
        ul_vec = 20 if n <= 4096 else 8
        ul_lib = 150 if n <= 4096 else 40

        t_rec = ukur_waktu_ms(fft_lib.fft_radix2_recursive, x_list, ul_py)
        t_itr = ukur_waktu_ms(fft_lib.fft_radix2_iterative, x_list, ul_py)
        t_vec = ukur_waktu_ms(fft_lib.fft_radix2_vectorized, x_np, ul_vec)
        t_np = ukur_waktu_ms(np.fft.fft, x_np, ul_lib)
        t_sp = ukur_waktu_ms(scipy_fft.fft, x_np, ul_lib)

        hasil_tabel.append(
            {
                "n": float(n),
                "waktu_rekursif_ms": t_rec,
                "waktu_iteratif_ms": t_itr,
                "waktu_vektorisasi_ms": t_vec,
                "waktu_numpy_ms": t_np,
                "waktu_scipy_ms": t_sp,
                "galat_rekursif_vs_numpy": err_rec_np,
                "galat_iteratif_vs_scipy": err_itr_sp,
                "galat_vektorisasi_vs_numpy": err_vec_np,
            }
        )
        print(
            f"{n:6d} | {t_rec:10.3f} | {t_itr:10.3f} | {t_vec:10.4f} | "
            f"{t_np:10.5f} | {t_sp:10.5f} | {err_vec_np:11.3e} | {err_itr_sp:11.3e}"
        )

    verifikasi_kesetaraan_denoising_audio(fft_lib)

    # Simpan CSV
    path_csv = OUTPUT_DIR / "LAPORAN - (Fast Fourier Transform) Perbandingan Manual vs Library.csv"
    with path_csv.open("w", newline="", encoding="utf-8") as berkas:
        penulis = csv.DictWriter(berkas, fieldnames=list(hasil_tabel[0].keys()))
        penulis.writeheader()
        for baris in hasil_tabel:
            penulis.writerow(
                {
                    "n": int(baris["n"]),
                    "waktu_rekursif_ms": f"{baris['waktu_rekursif_ms']:.6f}",
                    "waktu_iteratif_ms": f"{baris['waktu_iteratif_ms']:.6f}",
                    "waktu_vektorisasi_ms": f"{baris['waktu_vektorisasi_ms']:.6f}",
                    "waktu_numpy_ms": f"{baris['waktu_numpy_ms']:.6f}",
                    "waktu_scipy_ms": f"{baris['waktu_scipy_ms']:.6f}",
                    "galat_rekursif_vs_numpy": f"{baris['galat_rekursif_vs_numpy']:.4e}",
                    "galat_iteratif_vs_scipy": f"{baris['galat_iteratif_vs_scipy']:.4e}",
                    "galat_vektorisasi_vs_numpy": f"{baris['galat_vektorisasi_vs_numpy']:.4e}",
                }
            )

    ns = [int(r["n"]) for r in hasil_tabel]

    # Grafik 1: Perbandingan Waktu Eksekusi (skala log-log)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(ns, [r["waktu_rekursif_ms"] for r in hasil_tabel], "o-", color="#dc2626", linewidth=2.0, label="Radix-2 FFT Rekursif (Python murni)")
    ax.plot(ns, [r["waktu_iteratif_ms"] for r in hasil_tabel], "s-", color="#d97706", linewidth=2.0, label="Radix-2 FFT Iteratif Butterfly (Python murni)")
    ax.plot(ns, [r["waktu_vektorisasi_ms"] for r in hasil_tabel], "^-", color="#0f766e", linewidth=2.1, label="Radix-2 FFT Butterfly Tervektorisasi (Mandiri)")
    ax.plot(ns, [r["waktu_numpy_ms"] for r in hasil_tabel], "D-", color="#2563eb", linewidth=1.9, label="NumPy numpy.fft.fft")
    ax.plot(ns, [r["waktu_scipy_ms"] for r in hasil_tabel], "v--", color="#7c3aed", linewidth=1.8, label="SciPy scipy.fft.fft")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_title("Perbandingan Waktu Eksekusi: Radix-2 FFT Mandiri vs NumPy & SciPy")
    ax.set_xlabel("Jumlah Sampel N (skala log berbasis 2)")
    ax.set_ylabel("Waktu Eksekusi Rata-Rata (ms, skala log)")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR
        / "VISUALISASI - (Fast Fourier Transform) Perbandingan Waktu Eksekusi FFT Manual vs Library.png",
        dpi=200,
    )
    plt.close(fig)

    # Grafik 2: Perbandingan Galat Numerik Maksimum (terpisah)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(ns, [r["galat_rekursif_vs_numpy"] for r in hasil_tabel], "o-", color="#dc2626", linewidth=1.9, label="max |FFT_rekursif - numpy.fft|")
    ax.plot(ns, [r["galat_iteratif_vs_scipy"] for r in hasil_tabel], "s--", color="#d97706", linewidth=1.9, label="max |FFT_iteratif - scipy.fft|")
    ax.plot(ns, [r["galat_vektorisasi_vs_numpy"] for r in hasil_tabel], "^-", color="#0f766e", linewidth=2.1, label="max |FFT_vektorisasi - numpy.fft|")
    ax.axhline(1e-10, color="#334155", linestyle=":", linewidth=1.5, label="Batas Toleransi Verifikasi (1e-10)")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_ylim(1e-15, 1e-9)
    ax.set_title("Verifikasi Kesetaraan Matematis: Galat Maksimum Radix-2 FFT Mandiri vs Pustaka")
    ax.set_xlabel("Jumlah Sampel N (skala log berbasis 2)")
    ax.set_ylabel("Galat Absolut Maksimum (skala log)")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=9.0)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR
        / "VISUALISASI - (Fast Fourier Transform) Perbandingan Galat Numerik FFT Manual vs Library.png",
        dpi=200,
    )
    plt.close(fig)

    print("-" * 108)
    print(f"Semua verifikasi LULUS. Laporan perbandingan tersimpan di: {path_csv}")


if __name__ == "__main__":
    main()
