"""
Perbandingan Kinerja dan Akurasi DFT Mandiri vs Pustaka NumPy dan SciPy.

Skrip ini membandingkan dua implementasi DFT mandiri dari library internal
(`dft_manual` berbasis loop Python murni dan `dft_matrix` berbasis perkalian
matriks transformasi W @ x) melawan `numpy.fft.fft` dan `scipy.fft.fft` pada
ukuran sinyal N in {64, 128, 256, 512, 1024}.

RUMUS MATEMATIS YANG DIVERIFIKASI:
1. Kesetaraan Numerik:
   galat_maks = max_{0 <= k < N} |X_mandiri[k] - X_pustaka[k]| < 1e-10
2. Kompleksitas Waktu Asimtotik:
   - DFT Langsung (dft_manual & dft_matrix): O(N^2)
   - Implementasi FFT Pustaka (numpy.fft & scipy.fft): O(N log_2 N)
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
LIB_DIR = BASE_DIR / "lib"
OUTPUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"

DAFTAR_N = [64, 128, 256, 512, 1024]


def muat_library_dft():
    """Memuat modul LIBRARY - (Discrete Fourier Transform) Math Library.py."""
    path_lib = LIB_DIR / "LIBRARY - (Discrete Fourier Transform) Math Library.py"
    spec = importlib.util.spec_from_file_location("dft_math_lib", path_lib)
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuat library DFT dari {path_lib}")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def ukur_waktu_ms(fungsi: Callable, argumen, ulangan: int) -> float:
    """Mengukur waktu eksekusi rata-rata dalam milidetik secara akurat."""
    mulai = time.perf_counter()
    for _ in range(ulangan):
        fungsi(argumen)
    selesai = time.perf_counter()
    return ((selesai - mulai) / float(ulangan)) * 1000.0


def konfigurasi_gaya_plot() -> None:
    """Menyetel gaya visual Matplotlib agar grafik profesional dan terbaca jelas."""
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


def main() -> None:
    """Menjalankan benchmark kesetaraan matematis dan waktu eksekusi DFT."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    konfigurasi_gaya_plot()

    dft_lib = muat_library_dft()
    rng = np.random.default_rng(2025)
    hasil_tabel: List[Dict[str, float]] = []

    print("=" * 94)
    print("PERBANDINGAN DFT MANDIRI (MANUAL & MATRIKS) VS NUMPY.FFT & SCIPY.FFT")
    print("=" * 94)
    print(
        f"{'N':>6} | {'Manual (ms)':>11} | {'Matriks (ms)':>12} | "
        f"{'NumPy (ms)':>10} | {'SciPy (ms)':>10} | {'Err Man-NP':>11} | {'Err Mat-SP':>11}"
    )
    print("-" * 94)

    for n in DAFTAR_N:
        x_np = rng.standard_normal(n)
        x_list = x_np.tolist()

        # Hitung hasil aktual untuk validasi kesetaraan matematis
        X_manual = np.asarray(dft_lib.dft_manual(x_list), dtype=np.complex128)
        X_matrix = dft_lib.dft_matrix(x_np)
        X_numpy = np.fft.fft(x_np)
        X_scipy = scipy_fft.fft(x_np)

        err_manual_np = float(np.max(np.abs(X_manual - X_numpy)))
        err_matrix_np = float(np.max(np.abs(X_matrix - X_numpy)))
        err_matrix_sp = float(np.max(np.abs(X_matrix - X_scipy)))

        if err_manual_np >= 1e-10 or err_matrix_np >= 1e-10 or err_matrix_sp >= 1e-10:
            raise AssertionError(
                f"Galat numerik melebihi ambang 1e-10 pada N={n}: "
                f"manual={err_manual_np:.2e}, matrix={err_matrix_np:.2e}"
            )

        ulangan_manual = 3 if n <= 256 else 1
        ulangan_matriks = 10 if n <= 512 else 5
        ulangan_lib = 300

        t_manual = ukur_waktu_ms(dft_lib.dft_manual, x_list, ulangan_manual)
        t_matrix = ukur_waktu_ms(dft_lib.dft_matrix, x_np, ulangan_matriks)
        t_numpy = ukur_waktu_ms(np.fft.fft, x_np, ulangan_lib)
        t_scipy = ukur_waktu_ms(scipy_fft.fft, x_np, ulangan_lib)

        hasil_tabel.append(
            {
                "n": float(n),
                "waktu_manual_ms": t_manual,
                "waktu_matriks_ms": t_matrix,
                "waktu_numpy_ms": t_numpy,
                "waktu_scipy_ms": t_scipy,
                "galat_manual_vs_numpy": err_manual_np,
                "galat_matriks_vs_numpy": err_matrix_np,
                "galat_matriks_vs_scipy": err_matrix_sp,
            }
        )
        print(
            f"{n:6d} | {t_manual:11.4f} | {t_matrix:12.4f} | "
            f"{t_numpy:10.5f} | {t_scipy:10.5f} | {err_manual_np:11.3e} | {err_matrix_sp:11.3e}"
        )

    # Simpan laporan CSV
    path_csv = OUTPUT_DIR / "LAPORAN - (Discrete Fourier Transform) Perbandingan Manual vs Library.csv"
    with path_csv.open("w", newline="", encoding="utf-8") as berkas:
        penulis = csv.DictWriter(berkas, fieldnames=list(hasil_tabel[0].keys()))
        penulis.writeheader()
        for baris in hasil_tabel:
            penulis.writerow(
                {
                    "n": int(baris["n"]),
                    "waktu_manual_ms": f"{baris['waktu_manual_ms']:.6f}",
                    "waktu_matriks_ms": f"{baris['waktu_matriks_ms']:.6f}",
                    "waktu_numpy_ms": f"{baris['waktu_numpy_ms']:.6f}",
                    "waktu_scipy_ms": f"{baris['waktu_scipy_ms']:.6f}",
                    "galat_manual_vs_numpy": f"{baris['galat_manual_vs_numpy']:.4e}",
                    "galat_matriks_vs_numpy": f"{baris['galat_matriks_vs_numpy']:.4e}",
                    "galat_matriks_vs_scipy": f"{baris['galat_matriks_vs_scipy']:.4e}",
                }
            )

    ns = [int(r["n"]) for r in hasil_tabel]

    # Grafik 1: Perbandingan Waktu Eksekusi (skala logaritmik)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(
        ns,
        [r["waktu_manual_ms"] for r in hasil_tabel],
        marker="o",
        linewidth=2.0,
        color="#dc2626",
        label="DFT Manual Loop Python O(N^2)",
    )
    ax.plot(
        ns,
        [r["waktu_matriks_ms"] for r in hasil_tabel],
        marker="s",
        linewidth=2.0,
        color="#d97706",
        label="DFT Matriks Mandiri W @ x O(N^2)",
    )
    ax.plot(
        ns,
        [r["waktu_numpy_ms"] for r in hasil_tabel],
        marker="^",
        linewidth=2.0,
        color="#2563eb",
        label="NumPy numpy.fft.fft O(N log N)",
    )
    ax.plot(
        ns,
        [r["waktu_scipy_ms"] for r in hasil_tabel],
        marker="D",
        linewidth=1.8,
        linestyle="--",
        color="#16a34a",
        label="SciPy scipy.fft.fft O(N log N)",
    )
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_title("Perbandingan Waktu Eksekusi: DFT Mandiri vs NumPy & SciPy")
    ax.set_xlabel("Jumlah Sampel N")
    ax.set_ylabel("Waktu Eksekusi Rata-Rata (ms, skala log)")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR
        / "VISUALISASI - (Discrete Fourier Transform) Perbandingan Waktu Eksekusi DFT Manual vs Library.png",
        dpi=200,
    )
    plt.close(fig)

    # Grafik 2: Perbandingan Galat Numerik Maksimum (terpisah)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(
        ns,
        [r["galat_manual_vs_numpy"] for r in hasil_tabel],
        marker="o",
        linewidth=2.0,
        color="#2563eb",
        label="max |X_manual - X_numpy|",
    )
    ax.plot(
        ns,
        [r["galat_matriks_vs_scipy"] for r in hasil_tabel],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#0f766e",
        label="max |X_matriks - X_scipy|",
    )
    ax.axhline(
        1e-10,
        color="#dc2626",
        linestyle=":",
        linewidth=1.6,
        label="Batas Toleransi Verifikasi (1e-10)",
    )
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_title("Verifikasi Kesetaraan Matematis: Galat Maksimum DFT Mandiri vs Pustaka")
    ax.set_xlabel("Jumlah Sampel N")
    ax.set_ylabel("Galat Absolut Maksimum (skala log)")
    ax.set_ylim(1e-15, 1e-9)
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR
        / "VISUALISASI - (Discrete Fourier Transform) Perbandingan Galat Numerik DFT Manual vs Library.png",
        dpi=200,
    )
    plt.close(fig)

    print("-" * 94)
    print(f"Semua verifikasi galat < 1e-10 LULUS. Laporan tersimpan di: {path_csv}")


if __name__ == "__main__":
    main()
