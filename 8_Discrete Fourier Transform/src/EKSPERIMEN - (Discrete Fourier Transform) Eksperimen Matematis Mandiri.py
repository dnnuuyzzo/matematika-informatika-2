"""
Eksperimen Matematis Mandiri untuk Discrete Fourier Transform (DFT).

Skrip ini mendemonstrasikan tiga eksperimen inti secara kuantitatif menggunakan
implementasi DFT dan IDFT mandiri dari library internal:
1. Pembuktian eksak frekuensi, amplitudo, fase, rekonstruksi IDFT, dan Teorema
   Parseval pada sinyal sintetis multi-nada:
      x[n] = 1.5 * cos(2*pi*50*t_n + pi/4) + 0.8 * sin(2*pi*120*t_n)
   dengan f_s = 1000 Hz dan N = 500 (Delta_f = 2.0 Hz).
2. Pengaruh jumlah sampel N in {64, 128, 256, 512} terhadap resolusi frekuensi
   Delta_f = f_s / N dalam memisahkan dua nada berdekatan (100 Hz dan 108 Hz).
3. Demonstrasi fenomena aliasing Nyquist saat frekuensi sinyal f = 70 Hz
   melampaui batas Nyquist f_Nyq = f_s / 2 = 50 Hz (pada f_s = 100 Hz), sehingga
   muncul sebagai frekuensi alias f_alias = |f_s - f| = 30 Hz.

RUMUS MATEMATIS:
- Forward DFT : X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2*pi*k*n / N)
- Inverse DFT : x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(+i * 2*pi*k*n / N)
- Identitas   : 0.8 * sin(2*pi*120*t) = 0.8 * cos(2*pi*120*t - pi/2)
- Resolusi    : Delta_f = f_s / N
- Aliasing    : f_alias = |f - round(f / f_s) * f_s| = |70 - 100| = 30 Hz
"""

from __future__ import annotations

import csv
import importlib.util
import math
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
OUTPUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"


def muat_library_dft():
    """Memuat modul LIBRARY - (Discrete Fourier Transform) Math Library.py."""
    path_lib = LIB_DIR / "LIBRARY - (Discrete Fourier Transform) Math Library.py"
    spec = importlib.util.spec_from_file_location("dft_math_lib", path_lib)
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuat library DFT dari {path_lib}")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def konfigurasi_gaya_plot() -> None:
    """Menyetel gaya visual grafik agar konsisten, bersih, dan mudah dibaca."""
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


def eksperimen_1_pembuktian_multinada(dft_lib) -> List[Dict[str, str]]:
    """
    Skenario 1: Verifikasi eksak frekuensi, amplitudo, fase, IDFT, dan Parseval.
    Menghasilkan dua grafik terpisah: spektrum amplitudo dan spektrum fase.
    """
    fs = 1000.0
    n = 500
    t = np.arange(n, dtype=np.float64) / fs

    # Sinyal analitik: x[n] = 1.5*cos(2*pi*50*t + pi/4) + 0.8*sin(2*pi*120*t)
    x = 1.5 * np.cos(2.0 * np.pi * 50.0 * t + math.pi / 4.0) + 0.8 * np.sin(
        2.0 * np.pi * 120.0 * t
    )
    X = dft_lib.dft_matrix(x)
    x_rek = dft_lib.idft_matrix(X)
    freqs = dft_lib.bin_frekuensi(n, fs, satu_sisi=True)
    amps = dft_lib.spektrum_amplitudo(X)
    fase = dft_lib.spektrum_fase(X, satu_sisi=True, ambang_magnitudo=1.0)

    bin_50 = int(round(50.0 * n / fs))
    bin_120 = int(round(120.0 * n / fs))

    galat_idft = float(np.max(np.abs(x - x_rek.real)))
    parseval = dft_lib.verifikasi_parseval(x, X, tol=1e-9)
    simetri = dft_lib.verifikasi_simetri_konjugat(X, tol=1e-9)

    print("\n[SKENARIO 1] Pembuktian Eksak DFT Multi-Nada (f_s = 1000 Hz, N = 500)")
    print(
        f"  Komponen 50 Hz  -> A = {amps[bin_50]:.6f} (eksak 1.500000), "
        f"phi = {fase[bin_50]:+.6f} rad (eksak {math.pi / 4:+.6f} rad)"
    )
    print(
        f"  Komponen 120 Hz -> A = {amps[bin_120]:.6f} (eksak 0.800000), "
        f"phi = {fase[bin_120]:+.6f} rad (eksak {-math.pi / 2:+.6f} rad)"
    )
    print(
        f"  Galat IDFT = {galat_idft:.3e} | Selisih Parseval = {parseval['selisih_absolut']:.3e} | "
        f"Galat Simetri = {simetri['galat_maksimum']:.3e}"
    )

    # Grafik 1A: Spektrum Amplitudo Multi-Nada
    mask = freqs <= 200.0
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    markerline, stemlines, baseline = ax.stem(
        freqs[mask], amps[mask], linefmt="#2563eb", markerfmt="o", basefmt="#94a3b8"
    )
    plt.setp(markerline, markersize=4.5, color="#1d4ed8")
    plt.setp(stemlines, linewidth=1.4)

    ax.annotate(
        f"f1 = 50 Hz\nA1 = {amps[bin_50]:.4f}",
        xy=(50.0, amps[bin_50]),
        xytext=(68.0, 1.42),
        fontsize=9.8,
        fontweight="bold",
        color="#dc2626",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.1},
    )
    ax.annotate(
        f"f2 = 120 Hz\nA2 = {amps[bin_120]:.4f}",
        xy=(120.0, amps[bin_120]),
        xytext=(138.0, 0.96),
        fontsize=9.8,
        fontweight="bold",
        color="#0f766e",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.1},
    )

    ax.set_title("Eksperimen 1A: Spektrum Amplitudo Eksak Sinyal Multi-Nada (N = 500)")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Amplitudo A[k] = 2|X[k]| / N")
    ax.set_xlim(0.0, 200.0)
    ax.set_ylim(0.0, 1.8)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR
        / "VISUALISASI - (Discrete Fourier Transform) Eksperimen Spektrum Amplitudo Multi-Nada.png",
        dpi=200,
    )
    plt.close(fig)

    # Grafik 1B: Spektrum Fase Multi-Nada (terpisah)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    markerline, stemlines, baseline = ax.stem(
        freqs[mask], fase[mask], linefmt="#7c3aed", markerfmt="s", basefmt="#94a3b8"
    )
    plt.setp(markerline, markersize=5.5, color="#6d28d9")
    plt.setp(stemlines, linewidth=1.6)

    ax.axhline(math.pi / 4.0, color="#dc2626", linestyle="--", linewidth=1.0, label="+pi/4 rad (+45 deg)")
    ax.axhline(-math.pi / 2.0, color="#0f766e", linestyle="--", linewidth=1.0, label="-pi/2 rad (-90 deg)")
    ax.annotate(
        f"50 Hz: phi = +pi/4 ({fase[bin_50]:+.4f} rad)",
        xy=(50.0, fase[bin_50]),
        xytext=(68.0, 1.15),
        fontsize=9.5,
        fontweight="bold",
        color="#dc2626",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.1},
    )
    ax.annotate(
        f"120 Hz: phi = -pi/2 ({fase[bin_120]:+.4f} rad)",
        xy=(120.0, fase[bin_120]),
        xytext=(132.0, -1.05),
        fontsize=9.5,
        fontweight="bold",
        color="#0f766e",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.1},
    )

    ax.set_title("Eksperimen 1B: Spektrum Fase Eksak Sinyal Multi-Nada (Ambang |X[k]| >= 1.0)")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Sudut Fase phi[k] (radian)")
    ax.set_xlim(0.0, 200.0)
    ax.set_ylim(-2.1, 1.7)
    ax.grid(True)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(
        VIS_DIR
        / "VISUALISASI - (Discrete Fourier Transform) Eksperimen Spektrum Fase Multi-Nada.png",
        dpi=200,
    )
    plt.close(fig)

    return [
        {
            "skenario": "Skenario 1 - Multi-Nada 50 Hz",
            "parameter": "f_s=1000 Hz, N=500",
            "hasil_terukur": f"A={amps[bin_50]:.6f}, phi={fase[bin_50]:+.6f} rad",
            "nilai_teoretis": f"A=1.500000, phi={math.pi / 4:+.6f} rad",
            "catatan": f"err_IDFT={galat_idft:.2e}; err_Parseval={parseval['selisih_absolut']:.2e}",
        },
        {
            "skenario": "Skenario 1 - Multi-Nada 120 Hz",
            "parameter": "f_s=1000 Hz, N=500",
            "hasil_terukur": f"A={amps[bin_120]:.6f}, phi={fase[bin_120]:+.6f} rad",
            "nilai_teoretis": f"A=0.800000, phi={-math.pi / 2:+.6f} rad",
            "catatan": f"err_Simetri={simetri['galat_maksimum']:.2e}",
        },
    ]


def eksperimen_2_resolusi_frekuensi(dft_lib) -> List[Dict[str, str]]:
    """
    Skenario 2: Pengaruh N terhadap resolusi frekuensi Delta_f = f_s / N
    untuk memisahkan dua nada berdekatan 100 Hz dan 108 Hz (jarak 8 Hz).
    """
    fs = 1000.0
    f1, f2 = 100.0, 108.0
    daftar_n = [64, 128, 256, 512]
    gaya = {
        64: ("#dc2626", ":", "o"),
        128: ("#d97706", "-.", "s"),
        256: ("#2563eb", "--", "^"),
        512: ("#15803d", "-", "D"),
    }

    baris_laporan: List[Dict[str, str]] = []
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    print("\n[SKENARIO 2] Pengaruh Jumlah Sampel N terhadap Resolusi Frekuensi (100 Hz vs 108 Hz)")

    for n in daftar_n:
        t = np.arange(n, dtype=np.float64) / fs
        x = np.cos(2.0 * np.pi * f1 * t) + np.cos(2.0 * np.pi * f2 * t)
        X = dft_lib.dft_matrix(x)
        freqs = dft_lib.bin_frekuensi(n, fs, satu_sisi=True)
        amps = dft_lib.spektrum_amplitudo(X)
        df = dft_lib.resolusi_frekuensi(n, fs)

        mask = (freqs >= 65.0) & (freqs <= 145.0)
        warna, ls, marker = gaya[n]
        ax.plot(
            freqs[mask],
            amps[mask],
            color=warna,
            linestyle=ls,
            marker=marker,
            markersize=4.8,
            linewidth=1.6,
            label=f"N = {n:3d}  (Delta_f = {df:.2f} Hz)",
        )

        # Cek jumlah puncak lokal pada rentang 80..130 Hz
        puncak_terpisah = dft_lib.ekstrak_puncak_frekuensi(
            freqs, amps, jumlah_puncak=2, f_min=85.0, f_max=125.0, jarak_min_hz=5.0
        )
        # Filter puncak dengan amplitudo signifikan (>= 50% puncak tertinggi)
        puncak_valid = [p for p in puncak_terpisah if p["rasio_dominan"] >= 0.55]
        status = "Terpisah jelas" if len(puncak_valid) >= 2 and df <= 4.0 else "Menyatu / kabur"
        ringkas_f = ", ".join(f"{p['frekuensi_hz']:.1f} Hz" for p in puncak_valid)
        print(f"  N = {n:3d} | Delta_f = {df:6.2f} Hz | Puncak: [{ringkas_f}] | Status: {status}")

        baris_laporan.append(
            {
                "skenario": f"Skenario 2 - Resolusi N={n}",
                "parameter": f"f_s=1000 Hz, f1=100 Hz, f2=108 Hz",
                "hasil_terukur": f"Delta_f={df:.4f} Hz; puncak=[{ringkas_f}]",
                "nilai_teoretis": "Syarat pisah: Delta_f < 8.0 Hz",
                "catatan": status,
            }
        )

    ax.axvline(f1, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.65, label="Frekuensi asli: 100 & 108 Hz")
    ax.axvline(f2, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.65)
    ax.set_title("Eksperimen 2: Resolusi Frekuensi vs Jumlah Sampel N (100 Hz & 108 Hz)")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Amplitudo A[k] = 2|X[k]| / N")
    ax.set_xlim(65.0, 145.0)
    ax.set_ylim(0.0, 1.35)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.2)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR
        / "VISUALISASI - (Discrete Fourier Transform) Eksperimen Resolusi Frekuensi vs Jumlah Sampel.png",
        dpi=200,
    )
    plt.close(fig)
    return baris_laporan


def eksperimen_3_aliasing_nyquist(dft_lib) -> List[Dict[str, str]]:
    """
    Skenario 3: Demonstrasi efek aliasing Nyquist pada sinyal f = 70 Hz.
    - Sampling tidak memenuhi Nyquist: f_s = 100 Hz (f_Nyq = 50 Hz) -> muncul di 30 Hz.
    - Sampling memenuhi Nyquist      : f_s = 200 Hz (f_Nyq = 100 Hz) -> muncul di 70 Hz.
    """
    f_asli = 70.0
    durasi = 1.0

    # Kasus 1: Undersampling (f_s = 100 Hz, N = 100)
    fs_rendah = 100.0
    n_rendah = int(fs_rendah * durasi)
    t_rendah = np.arange(n_rendah, dtype=np.float64) / fs_rendah
    x_rendah = np.cos(2.0 * np.pi * f_asli * t_rendah)
    X_rendah = dft_lib.dft_matrix(x_rendah)
    freqs_rendah = dft_lib.bin_frekuensi(n_rendah, fs_rendah, satu_sisi=True)
    amps_rendah = dft_lib.spektrum_amplitudo(X_rendah)
    f_alias, amp_alias, _ = dft_lib.frekuensi_dominan(freqs_rendah, amps_rendah, f_min=1.0)

    # Kasus 2: Sampling memadai (f_s = 200 Hz, N = 200)
    fs_cukup = 200.0
    n_cukup = int(fs_cukup * durasi)
    t_cukup = np.arange(n_cukup, dtype=np.float64) / fs_cukup
    x_cukup = np.cos(2.0 * np.pi * f_asli * t_cukup)
    X_cukup = dft_lib.dft_matrix(x_cukup)
    freqs_cukup = dft_lib.bin_frekuensi(n_cukup, fs_cukup, satu_sisi=True)
    amps_cukup = dft_lib.spektrum_amplitudo(X_cukup)
    f_benar, amp_benar, _ = dft_lib.frekuensi_dominan(freqs_cukup, amps_cukup, f_min=1.0)

    print("\n[SKENARIO 3] Demonstrasi Aliasing Nyquist (Sinyal Asli f = 70 Hz)")
    print(f"  f_s = 100 Hz (f_Nyq =  50 Hz) -> Terdeteksi di {f_alias:.1f} Hz (A = {amp_alias:.4f}) [ALIAS!]")
    print(f"  f_s = 200 Hz (f_Nyq = 100 Hz) -> Terdeteksi di {f_benar:.1f} Hz (A = {amp_benar:.4f}) [BENAR]")

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(
        freqs_cukup,
        amps_cukup,
        color="#15803d",
        linewidth=2.0,
        label=f"Sampling memadai f_s = 200 Hz (puncak benar di {f_benar:.0f} Hz)",
    )
    ax.plot(
        freqs_rendah,
        amps_rendah,
        color="#dc2626",
        linewidth=2.2,
        linestyle="--",
        label=f"Undersampling f_s = 100 Hz (puncak alias di {f_alias:.0f} Hz)",
    )
    ax.axvline(
        50.0,
        color="#ea580c",
        linestyle=":",
        linewidth=1.7,
        label="Batas Nyquist saat f_s = 100 Hz (f_Nyq = 50 Hz)",
    )

    ax.annotate(
        "Frekuensi Alias = |100 - 70| = 30 Hz",
        xy=(f_alias, amp_alias),
        xytext=(3.0, 1.08),
        fontsize=9.3,
        fontweight="bold",
        color="#dc2626",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.1},
    )
    ax.annotate(
        "Frekuensi Asli = 70 Hz",
        xy=(f_benar, amp_benar),
        xytext=(64.0, 1.08),
        fontsize=9.3,
        fontweight="bold",
        color="#15803d",
        arrowprops={"arrowstyle": "->", "color": "#15803d", "lw": 1.1},
    )

    ax.set_title("Eksperimen 3: Demonstrasi Efek Aliasing Nyquist untuk Sinyal f = 70 Hz")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Amplitudo A[k] = 2|X[k]| / N")
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 1.52)
    ax.grid(True)
    ax.legend(loc="upper center", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(
        VIS_DIR / "VISUALISASI - (Discrete Fourier Transform) Eksperimen Aliasing Nyquist.png",
        dpi=200,
    )
    plt.close(fig)

    return [
        {
            "skenario": "Skenario 3 - Undersampling",
            "parameter": "f_asli=70 Hz, f_s=100 Hz, f_Nyq=50 Hz",
            "hasil_terukur": f"f_dom={f_alias:.2f} Hz, A={amp_alias:.4f}",
            "nilai_teoretis": "f_alias = |100 - 70| = 30.00 Hz",
            "catatan": "Terjadi pelipatan spektrum (aliasing)",
        },
        {
            "skenario": "Skenario 3 - Memenuhi Nyquist",
            "parameter": "f_asli=70 Hz, f_s=200 Hz, f_Nyq=100 Hz",
            "hasil_terukur": f"f_dom={f_benar:.2f} Hz, A={amp_benar:.4f}",
            "nilai_teoretis": "f_asli = 70.00 Hz",
            "catatan": "Bebas aliasing (f_asli < f_Nyq)",
        },
    ]


def main() -> None:
    """Menjalankan seluruh rangkaian eksperimen matematis mandiri DFT."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    konfigurasi_gaya_plot()

    dft_lib = muat_library_dft()
    semua_baris: List[Dict[str, str]] = []
    semua_baris.extend(eksperimen_1_pembuktian_multinada(dft_lib))
    semua_baris.extend(eksperimen_2_resolusi_frekuensi(dft_lib))
    semua_baris.extend(eksperimen_3_aliasing_nyquist(dft_lib))

    path_csv = OUTPUT_DIR / "LAPORAN - (Discrete Fourier Transform) Eksperimen Matematis Mandiri.csv"
    kolom = ["skenario", "parameter", "hasil_terukur", "nilai_teoretis", "catatan"]
    with path_csv.open("w", newline="", encoding="utf-8") as berkas:
        penulis = csv.DictWriter(berkas, fieldnames=kolom)
        penulis.writeheader()
        penulis.writerows(semua_baris)

    print(f"\nLaporan eksperimen tersimpan di: {path_csv}")


if __name__ == "__main__":
    main()
