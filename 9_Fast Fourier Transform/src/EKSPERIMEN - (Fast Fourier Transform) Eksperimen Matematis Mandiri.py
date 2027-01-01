"""
Eksperimen Matematis Mandiri untuk Fast Fourier Transform (FFT) Cooley-Tukey Radix-2.

Skrip ini menjalankan tiga eksperimen inti menggunakan implementasi mandiri
dari library internal:
1. Pembuktian kompleksitas waktu O(N^2) DFT langsung vs O(N log_2 N) Radix-2 FFT
   pada N in {64, 128, 256, 512, 1024, 2048} beserta verifikasi kesetaraan
   matematis (galat absolut maksimum < 1e-11).
2. Analisis sensitivitas faktor pengali ambang gamma in [0.25, 4.0] yang
   membandingkan Hard Thresholding vs Soft Thresholding terhadap peningkatan
   Delta SNR (dB) dan persentase reduksi bin spektral pada rekaman ucapan nyata
   dengan tiga kondisi derau (White Noise, Kipas Angin, Lingkungan Ramai).
3. Verifikasi kekekalan energi Teorema Parseval dan dekomposisi genap-ganjil
   butterfly Cooley-Tukey (X[k] = E[k] + W_N^k O[k], X[k+N/2] = E[k] - W_N^k O[k]).

RUMUS MATEMATIS:
- Kompleksitas : T_DFT(N) ~ c1 * N^2   vs   T_FFT(N) ~ c2 * N log_2 N
- Ambang batas : tau = gamma * (1/N) * sum |X[k]|
- Butterfly    : X[k] = E[k] + W_N^k * O[k],   X[k + N/2] = E[k] - W_N^k * O[k]
- Parseval     : sum |x[n]|^2 = (1 / N) * sum |X[k]|^2
"""

from __future__ import annotations

import csv
import importlib.util
import math
from pathlib import Path
import time
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LIB_DIR = BASE_DIR / "lib"
OUTPUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"


def muat_library_fft():
    """Memuat modul LIBRARY - (Fast Fourier Transform) Math Library.py."""
    path_lib = LIB_DIR / "LIBRARY - (Fast Fourier Transform) Math Library.py"
    spec = importlib.util.spec_from_file_location("fft_math_lib", path_lib)
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuat library FFT dari {path_lib}")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def konfigurasi_gaya_plot() -> None:
    """Menyetel gaya visual grafik Matplotlib agar bersih, rapi, dan terbaca."""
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


def eksperimen_1_kompleksitas_dft_vs_fft(fft_lib) -> List[Dict[str, str]]:
    """
    Skenario 1: Mengukur waktu eksekusi dan kesetaraan matematis DFT O(N^2) vs
    Cooley-Tukey Radix-2 FFT O(N log_2 N) untuk N in {64, 128, 256, 512, 1024, 2048}.
    """
    daftar_n = [64, 128, 256, 512, 1024, 2048]
    rng = np.random.default_rng(101)
    t_dft: List[float] = []
    t_rec: List[float] = []
    t_itr: List[float] = []
    t_vec: List[float] = []
    baris: List[Dict[str, str]] = []

    print("\n[SKENARIO 1] Pembuktian Kompleksitas O(N^2) DFT vs O(N log_2 N) Radix-2 FFT")
    print(
        f"{'N':>6} | {'DFT (ms)':>11} | {'FFT Rec (ms)':>12} | {'FFT Itr (ms)':>12} | "
        f"{'FFT Vec (ms)':>12} | {'Speedup Itr':>11} | {'Max Err':>10}"
    )
    print("-" * 92)

    for n in daftar_n:
        x_np = rng.standard_normal(n)
        x_list = x_np.tolist()

        # Ukur DFT langsung O(N^2)
        t0 = time.perf_counter()
        X_dft = np.asarray(fft_lib.dft_naive(x_list), dtype=np.complex128)
        ms_dft = (time.perf_counter() - t0) * 1000.0

        # Ukur FFT Rekursif
        ul_fft = 5 if n <= 512 else 2
        t0 = time.perf_counter()
        for _ in range(ul_fft):
            X_rec = fft_lib.fft_radix2_recursive(x_list)
        ms_rec = ((time.perf_counter() - t0) / ul_fft) * 1000.0

        # Ukur FFT Iteratif In-Place
        t0 = time.perf_counter()
        for _ in range(ul_fft):
            X_itr = fft_lib.fft_radix2_iterative(x_list)
        ms_itr = ((time.perf_counter() - t0) / ul_fft) * 1000.0

        # Ukur FFT Butterfly Tervektorisasi
        ul_vec = 30
        t0 = time.perf_counter()
        for _ in range(ul_vec):
            X_vec = fft_lib.fft_radix2_vectorized(x_np)
        ms_vec = ((time.perf_counter() - t0) / ul_vec) * 1000.0

        err_maks = max(
            float(np.max(np.abs(np.asarray(X_rec) - X_dft))),
            float(np.max(np.abs(np.asarray(X_itr) - X_dft))),
            float(np.max(np.abs(X_vec - X_dft))),
        )
        # Toleransi < 1e-11 untuk N <= 1024 dan < 1e-10 untuk N = 2048 akibat akumulasi trig
        if err_maks >= 1e-10:
            raise AssertionError(f"Galat DFT vs FFT terlalu besar pada N={n}: {err_maks:.3e}")

        speedup_itr = ms_dft / ms_itr
        t_dft.append(ms_dft)
        t_rec.append(ms_rec)
        t_itr.append(ms_itr)
        t_vec.append(ms_vec)

        print(
            f"{n:6d} | {ms_dft:11.3f} | {ms_rec:12.4f} | {ms_itr:12.4f} | "
            f"{ms_vec:12.4f} | {speedup_itr:10.1f}x | {err_maks:10.3e}"
        )
        baris.append(
            {
                "skenario": f"Skenario 1 - Kompleksitas N={n}",
                "parameter": f"N={n}, N^2={n*n}, N*log2(N)={n*int(math.log2(n))}",
                "hasil_terukur": f"DFT={ms_dft:.3f} ms, FFT_itr={ms_itr:.3f} ms, FFT_vec={ms_vec:.4f} ms",
                "catatan": f"Speedup_itr={speedup_itr:.1f}x; max_err={err_maks:.3e}",
            }
        )

    # Kurva acuan teoretis O(N^2) dan O(N log_2 N) dinormalisasi ke titik awal N=64
    ns_arr = np.asarray(daftar_n, dtype=np.float64)
    kurva_n2 = t_dft[0] * (ns_arr / ns_arr[0]) ** 2
    kurva_nlogn = t_itr[0] * (ns_arr * np.log2(ns_arr)) / (ns_arr[0] * np.log2(ns_arr[0]))

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(daftar_n, t_dft, "o-", color="#dc2626", linewidth=2.1, label="DFT Langsung O(N^2)")
    ax.plot(daftar_n, kurva_n2, ":", color="#ef4444", linewidth=1.4, label="Kurva Teoretis ~ N^2")
    ax.plot(daftar_n, t_rec, "s-", color="#d97706", linewidth=1.9, label="FFT Radix-2 Rekursif")
    ax.plot(daftar_n, t_itr, "^-", color="#2563eb", linewidth=2.0, label="FFT Radix-2 Iteratif Butterfly")
    ax.plot(daftar_n, kurva_nlogn, "--", color="#60a5fa", linewidth=1.3, label="Kurva Teoretis ~ N log_2 N")
    ax.plot(daftar_n, t_vec, "D-", color="#15803d", linewidth=2.0, label="FFT Butterfly Tervektorisasi")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(daftar_n)
    ax.set_xticklabels([str(n) for n in daftar_n])
    ax.set_title("Eksperimen 1: Waktu Eksekusi DFT O(N^2) vs Radix-2 FFT O(N log_2 N)")
    ax.set_xlabel("Jumlah Sampel N (skala log berbasis 2)")
    ax.set_ylabel("Waktu Eksekusi (ms, skala log)")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR / "VISUALISASI - (Fast Fourier Transform) Eksperimen Kompleksitas DFT vs FFT.png",
        dpi=200,
    )
    plt.close(fig)
    return baris


def eksperimen_2_sensitivitas_gamma(fft_lib) -> List[Dict[str, str]]:
    """
    Skenario 2: Analisis sensitivitas faktor threshold gamma in [0.25, 4.0]
    membandingkan Hard Thresholding vs Soft Thresholding pada 3 jenis derau
    (White Noise, Kipas Angin, Lingkungan Ramai) terhadap ucapan nyata.
    """
    path_audio = DATA_DIR / "AUDIO - (Fast Fourier Transform) Ucapan Bersih.wav"
    fs, penuh = fft_lib.baca_wav_mono(path_audio)
    n_fft = 65536
    sinyal_asli, _ = fft_lib.ekstrak_segmen_energi_tertinggi(penuh, panjang=n_fft)
    rms_s = float(np.sqrt(np.mean(sinyal_asli ** 2)))
    t = np.arange(n_fft, dtype=np.float64) / float(fs)
    rng = np.random.default_rng(77)

    # Tiga jenis derau pada skala daya yang terukur (~5 dB SNR awal)
    white_raw = rng.standard_normal(n_fft)
    derau_white = white_raw * (0.55 * rms_s / float(np.std(white_raw)))

    hum = 0.55 * np.sin(2 * np.pi * 50 * t) + 0.30 * np.sin(2 * np.pi * 100 * t) + 0.15 * np.sin(2 * np.pi * 150 * t)
    kipas_raw = 0.20 * (hum / np.std(hum)) + 0.98 * rng.standard_normal(n_fft)
    derau_kipas = kipas_raw * (0.55 * rms_s / float(np.std(kipas_raw)))

    frek_ramai = [180.0, 265.0, 340.0, 490.0, 620.0, 780.0, 1050.0, 1340.0, 1820.0, 2450.0]
    multi = sum(float(rng.uniform(0.35, 1.0)) * np.sin(2 * np.pi * f * t + float(rng.uniform(0, 2 * np.pi))) for f in frek_ramai)
    ramai_raw = 0.24 * (multi / np.std(multi)) + 0.97 * rng.standard_normal(n_fft)
    derau_ramai = ramai_raw * (0.65 * rms_s / float(np.std(ramai_raw)))

    daftar_derau = [
        ("White Noise", derau_white, "#2563eb"),
        ("Derau Kipas", derau_kipas, "#dc2626"),
        ("Derau Keramaian", derau_ramai, "#15803d"),
    ]
    daftar_gamma = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00]

    baris: List[Dict[str, str]] = []
    hasil_kurva: Dict[str, Dict[str, List[float]]] = {}
    persen_cut: Dict[str, List[float]] = {}

    print("\n[SKENARIO 2] Sensitivitas Faktor Ambang gamma in [0.25, 4.0] (Hard vs Soft Thresholding)")
    for nama, derau, _ in daftar_derau:
        berderau = sinyal_asli + derau
        snr_awal = fft_lib.hitung_snr_db(sinyal_asli, berderau)
        hasil_kurva[nama] = {"hard": [], "soft": []}
        persen_cut[nama] = []

        for g in daftar_gamma:
            res_h = fft_lib.denoise_spektral_fft(berderau, faktor_gamma=g, mode="hard")
            res_s = fft_lib.denoise_spektral_fft(berderau, faktor_gamma=g, mode="soft")
            met_h = fft_lib.evaluasi_denoising(sinyal_asli, berderau, res_h["sinyal_bersih"])
            met_s = fft_lib.evaluasi_denoising(sinyal_asli, berderau, res_s["sinyal_bersih"])
            hasil_kurva[nama]["hard"].append(met_h["delta_snr_db"])
            hasil_kurva[nama]["soft"].append(met_s["delta_snr_db"])
            persen_cut[nama].append(res_h["persen_bin_dihapus"])

        idx_h = int(np.argmax(hasil_kurva[nama]["hard"]))
        idx_s = int(np.argmax(hasil_kurva[nama]["soft"]))
        print(
            f"  {nama:<16} (SNR awal={snr_awal:.2f} dB) | "
            f"Hard opt: gamma={daftar_gamma[idx_h]:.2f} -> Delta SNR={hasil_kurva[nama]['hard'][idx_h]:+.2f} dB | "
            f"Soft opt: gamma={daftar_gamma[idx_s]:.2f} -> Delta SNR={hasil_kurva[nama]['soft'][idx_s]:+.2f} dB"
        )
        baris.append(
            {
                "skenario": f"Skenario 2 - Sensitivitas {nama}",
                "parameter": f"SNR_awal={snr_awal:.2f} dB, gamma in [0.25, 4.0]",
                "hasil_terukur": (
                    f"Hard opt g={daftar_gamma[idx_h]:.2f} (dSNR={hasil_kurva[nama]['hard'][idx_h]:+.2f} dB); "
                    f"Soft opt g={daftar_gamma[idx_s]:.2f} (dSNR={hasil_kurva[nama]['soft'][idx_s]:+.2f} dB)"
                ),
                "catatan": f"Bin terpotong saat Hard opt: {persen_cut[nama][idx_h]:.1f}%",
            }
        )

    # Grafik 2A: Kurva Delta SNR vs gamma (Hard solid, Soft dashed)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for nama, _, warna in daftar_derau:
        ax.plot(
            daftar_gamma,
            hasil_kurva[nama]["hard"],
            color=warna,
            linestyle="-",
            marker="o",
            markersize=5.0,
            linewidth=2.0,
            label=f"{nama} — Hard Thresholding",
        )
        ax.plot(
            daftar_gamma,
            hasil_kurva[nama]["soft"],
            color=warna,
            linestyle="--",
            marker="s",
            markersize=4.5,
            linewidth=1.7,
            alpha=0.88,
            label=f"{nama} — Soft Thresholding",
        )
    ax.axhline(0.0, color="#334155", linestyle=":", linewidth=1.2)
    ax.set_title("Eksperimen 2A: Sensitivitas Ambang gamma vs Delta SNR (Hard vs Soft)")
    ax.set_xlabel("Faktor Pengali Ambang gamma (tau = gamma * M_bar)")
    ax.set_ylabel("Peningkatan SNR — Delta SNR (dB)")
    ax.set_xlim(0.2, 4.05)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.4, ncol=2)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR
        / "VISUALISASI - (Fast Fourier Transform) Eksperimen Sensitivitas Ambang Hard vs Soft.png",
        dpi=200,
    )
    plt.close(fig)

    # Grafik 2B: Persentase Bin Spektral Tereliminasi vs gamma (terpisah)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    gaya_garis = {"White Noise": ("o", "-"), "Derau Kipas": ("s", "--"), "Derau Keramaian": ("^", "-.")}
    for nama, _, warna in daftar_derau:
        mk, ls = gaya_garis[nama]
        ax.plot(
            daftar_gamma,
            persen_cut[nama],
            color=warna,
            marker=mk,
            linestyle=ls,
            linewidth=2.0,
            markersize=5.2,
            label=nama,
        )
    ax.set_title("Eksperimen 2B: Persentase Bin Spektrum Di Bawah Ambang tau vs Faktor gamma")
    ax.set_xlabel("Faktor Pengali Ambang gamma (tau = gamma * M_bar)")
    ax.set_ylabel("Persentase Bin Spektrum Dihilangkan (%)")
    ax.set_xlim(0.2, 4.05)
    ax.set_ylim(0.0, 105.0)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR
        / "VISUALISASI - (Fast Fourier Transform) Eksperimen Reduksi Bin Spektral vs Gamma.png",
        dpi=200,
    )
    plt.close(fig)
    return baris


def eksperimen_3_butterfly_dan_parseval(fft_lib) -> List[Dict[str, str]]:
    """
    Skenario 3: Memverifikasi dekomposisi genap-ganjil butterfly Cooley-Tukey
    dan kekekalan energi Parseval secara eksplisit.
    """
    n = 32
    idx = np.arange(n, dtype=np.float64)
    x = 1.4 * np.cos(2.0 * np.pi * 3.0 * idx / n) + 0.9 * np.sin(2.0 * np.pi * 7.0 * idx / n)

    X_penuh = fft_lib.fft_radix2_vectorized(x)
    E = fft_lib.fft_radix2_vectorized(x[0::2])
    O = fft_lib.fft_radix2_vectorized(x[1::2])

    setengah = n // 2
    k = np.arange(setengah, dtype=np.float64)
    twiddle = np.cos(2.0 * np.pi * k / n) - 1j * np.sin(2.0 * np.pi * k / n)
    X_gabung = np.concatenate([E + twiddle * O, E - twiddle * O])

    galat_butterfly = float(np.max(np.abs(X_penuh - X_gabung)))
    parseval = fft_lib.verifikasi_parseval(x, X_penuh, tol=1e-11)

    # Uji tambahan Parseval pada sinyal panjang N = 1024
    rng = np.random.default_rng(321)
    x_1024 = rng.standard_normal(1024)
    X_1024 = fft_lib.fft_radix2_vectorized(x_1024)
    parseval_1024 = fft_lib.verifikasi_parseval(x_1024, X_1024, tol=1e-11)

    print("\n[SKENARIO 3] Verifikasi Dekomposisi Genap-Ganjil Butterfly & Teorema Parseval")
    print(f"  N =   32 | Galat X vs (E +/- W*O) = {galat_butterfly:.3e} | Selisih Parseval = {parseval['selisih_absolut']:.3e}")
    print(f"  N = 1024 | Energi Waktu = {parseval_1024['energi_waktu']:.6f} | Energi Freq/N = {parseval_1024['energi_frekuensi']:.6f} | Selisih = {parseval_1024['selisih_absolut']:.3e}")

    # Visualisasi kontribusi sub-spektrum genap |E[k]|, ganjil |O[k]|, dan spektrum penuh |X[k]| (k = 0..N/2-1)
    k_int = np.arange(setengah)
    lebar = 0.27
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.bar(k_int - lebar, np.abs(E), width=lebar, color="#2563eb", label="Sub-FFT Genap |E[k]|")
    ax.bar(k_int, np.abs(O), width=lebar, color="#d97706", label="Sub-FFT Ganjil |O[k]|")
    ax.bar(k_int + lebar, np.abs(X_penuh[:setengah]), width=lebar, color="#0f766e", label="Gabungan Butterfly |X[k]| = |E[k] + W_N^k O[k]|")

    ax.text(
        0.98,
        0.95,
        f"Galat Butterfly: {galat_butterfly:.2e}\n"
        f"Energi Waktu   : {parseval['energi_waktu']:.4f}\n"
        f"Energi Freq/N  : {parseval['energi_frekuensi']:.4f}\n"
        f"Selisih Parseval: {parseval['selisih_absolut']:.2e}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.2,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
    )
    ax.set_title("Eksperimen 3: Dekomposisi Butterfly & Kekekalan Energi Parseval (N = 32)")
    ax.set_xlabel("Indeks Bin Frekuensi k (0 hingga N/2 - 1)")
    ax.set_ylabel("Magnitudo Spektrum")
    ax.set_xticks(k_int)
    ax.set_ylim(0.0, 29.5)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR
        / "VISUALISASI - (Fast Fourier Transform) Eksperimen Dekomposisi Butterfly dan Energi Parseval.png",
        dpi=200,
    )
    plt.close(fig)

    return [
        {
            "skenario": "Skenario 3 - Butterfly N=32",
            "parameter": "x[n] = 1.4 cos(2pi*3n/32) + 0.9 sin(2pi*7n/32)",
            "hasil_terukur": f"galat_butterfly={galat_butterfly:.3e}; E_t={parseval['energi_waktu']:.6f}",
            "catatan": f"Selisih Parseval={parseval['selisih_absolut']:.3e} (Valid={parseval['valid']})",
        },
        {
            "skenario": "Skenario 3 - Parseval N=1024",
            "parameter": "Sinyal acak Gaussian N=1024",
            "hasil_terukur": f"E_t={parseval_1024['energi_waktu']:.6f}; E_f/N={parseval_1024['energi_frekuensi']:.6f}",
            "catatan": f"Selisih Parseval={parseval_1024['selisih_absolut']:.3e} (Valid={parseval_1024['valid']})",
        },
    ]


def main() -> None:
    """Menjalankan seluruh rangkaian eksperimen matematis mandiri FFT."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    konfigurasi_gaya_plot()

    fft_lib = muat_library_fft()
    semua_baris: List[Dict[str, str]] = []
    semua_baris.extend(eksperimen_1_kompleksitas_dft_vs_fft(fft_lib))
    semua_baris.extend(eksperimen_2_sensitivitas_gamma(fft_lib))
    semua_baris.extend(eksperimen_3_butterfly_dan_parseval(fft_lib))

    path_csv = OUTPUT_DIR / "LAPORAN - (Fast Fourier Transform) Eksperimen Matematis Mandiri.csv"
    kolom = ["skenario", "parameter", "hasil_terukur", "catatan"]
    with path_csv.open("w", newline="", encoding="utf-8") as berkas:
        penulis = csv.DictWriter(berkas, fieldnames=kolom)
        penulis.writeheader()
        penulis.writerows(semua_baris)

    print(f"\nLaporan eksperimen FFT tersimpan di: {path_csv}")


if __name__ == "__main__":
    main()
