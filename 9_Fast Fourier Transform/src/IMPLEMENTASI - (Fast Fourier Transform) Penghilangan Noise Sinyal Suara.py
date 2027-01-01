"""
Implementasi Penghilangan Noise Sinyal Suara Menggunakan Fast Fourier Transform (FFT).

Skrip ini memuat rekaman suara ucapan nyata dari folder data/ (16 kHz mono),
mengambil segmen pangkat dua sepanjang N = 65536 sampel (~4.1 detik), lalu
mensimulasikan dua kondisi derau lingkungan nyata:
1. Derau mesin kipas angin (hum harmonik 50/100/150 Hz + derau angin broadband).
2. Derau lingkungan ramai (komponen multitone latar + derau acak broadband).

Proses penghilangan noise menggunakan implementasi Cooley-Tukey Radix-2 FFT
dan IFFT mandiri dari library internal melalui filtrasi ambang domain frekuensi
berbasis rata-rata magnitudo spektrum.

RUMUS MATEMATIS:
1. Forward FFT Cooley-Tukey Radix-2 DIT:
   X[k]       = E[k] + W_N^k * O[k],    W_N^k = exp(-i * 2*pi*k / N)
   X[k + N/2] = E[k] - W_N^k * O[k]
2. Ambang Batas Spektral:
   M_bar = (1 / N) * sum_{k=0}^{N-1} |X[k]|
   tau   = gamma * M_bar
3. Filtrasi Hard Thresholding:
   X_fil[k] = X[k] jika |X[k]| >= tau, dan 0 jika |X[k]| < tau
4. Rekonstruksi Domain Waktu (IFFT Mandiri):
   x_hat[n] = Re( (1 / N) * conj( FFT( conj(X_fil[k]) ) ) )
5. Evaluasi Kualitas Sinyal:
   SNR (dB) = 10 * log10( sum(s[n]^2) / sum((s[n] - s_hat[n])^2) )
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LIB_DIR = BASE_DIR / "lib"
OUTPUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"

PANJANG_FFT = 65536
GAMMA_HARD_UTAMA = 1.35
GAMMA_SOFT_PEMBANDING = 0.55


def muat_library_fft():
    """Memuat modul LIBRARY - (Fast Fourier Transform) Math Library.py dari folder lib/."""
    path_lib = LIB_DIR / "LIBRARY - (Fast Fourier Transform) Math Library.py"
    spec = importlib.util.spec_from_file_location("fft_math_lib", path_lib)
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuat library FFT dari {path_lib}")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def konfigurasi_gaya_plot() -> None:
    """Menyetel tipografi dan estetika grafik Matplotlib yang bersih dan profesional."""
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


def bangkitkan_derau_kipas(n: int, fs: int, rms_sinyal: float, rng: np.random.Generator) -> np.ndarray:
    """
    Mensimulasikan derau mesin kipas angin: hum listrik 50/100/150 Hz + derau angin broadband.
    """
    t = np.arange(n, dtype=np.float64) / float(fs)
    hum = (
        0.55 * np.sin(2.0 * np.pi * 50.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 100.0 * t + 0.4)
        + 0.15 * np.sin(2.0 * np.pi * 150.0 * t + 1.1)
    )
    angin = rng.standard_normal(n)
    campuran = 0.20 * (hum / np.std(hum)) + 0.98 * (angin / np.std(angin))
    skala_target = 0.55 * rms_sinyal / float(np.std(campuran))
    return campuran * skala_target


def bangkitkan_derau_keramaian(n: int, fs: int, rms_sinyal: float, rng: np.random.Generator) -> np.ndarray:
    """
    Mensimulasikan derau lingkungan ramai: kombinasi multitone latar + derau acak broadband.
    """
    t = np.arange(n, dtype=np.float64) / float(fs)
    frekuensi_latar = [180.0, 265.0, 340.0, 490.0, 620.0, 780.0, 1050.0, 1340.0, 1820.0, 2450.0]
    multitone = np.zeros(n, dtype=np.float64)
    for f in frekuensi_latar:
        bobot = float(rng.uniform(0.35, 1.0))
        fase = float(rng.uniform(0.0, 2.0 * np.pi))
        multitone += bobot * np.sin(2.0 * np.pi * f * t + fase)
    broadband = rng.standard_normal(n)
    campuran = 0.24 * (multitone / np.std(multitone)) + 0.97 * (broadband / np.std(broadband))
    skala_target = 0.65 * rms_sinyal / float(np.std(campuran))
    return campuran * skala_target


def simpan_plot_sinyal_waktu(
    judul: str,
    fs: int,
    sinyal_asli: np.ndarray,
    sinyal_berderau: np.ndarray,
    sinyal_filter: np.ndarray,
    metrik: Dict[str, float],
    path_simpan: Path,
) -> None:
    """Menyimpan satu grafik domain waktu terpisah: sinyal berderau, hasil filter, dan referensi."""
    t = np.arange(len(sinyal_asli), dtype=np.float64) / float(fs)
    # Tampilkan rentang aktif 1.2 detik dengan energi tertinggi agar detail gelombang jelas
    panjang_tampil = int(1.2 * fs)
    kum = np.concatenate(([0.0], np.cumsum(sinyal_asli ** 2)))
    awal = int(np.argmax(kum[panjang_tampil:] - kum[:-panjang_tampil]))
    akhir = awal + panjang_tampil

    t_sub = t[awal:akhir]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(
        t_sub,
        sinyal_berderau[awal:akhir],
        color="#ef4444",
        alpha=0.42,
        linewidth=0.85,
        label=f"Sinyal Berderau (SNR = {metrik['snr_awal_db']:.2f} dB)",
    )
    ax.plot(
        t_sub,
        sinyal_filter[awal:akhir],
        color="#1d4ed8",
        alpha=0.88,
        linewidth=1.05,
        label=f"Hasil Filter FFT Mandiri (SNR = {metrik['snr_akhir_db']:.2f} dB)",
    )
    ax.plot(
        t_sub,
        sinyal_asli[awal:akhir],
        color="#15803d",
        alpha=0.55,
        linewidth=0.85,
        linestyle="--",
        label="Ucapan Bersih Referensi",
    )

    info = (
        f"Delta SNR : {metrik['delta_snr_db']:+.2f} dB\n"
        f"Reduksi MSE: {metrik['reduksi_mse_persen']:.1f}%\n"
        f"Korelasi r : {metrik['korelasi_awal']:.3f} -> {metrik['korelasi_akhir']:.3f}"
    )
    ax.text(
        0.98,
        0.96,
        info,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.3,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
    )

    ax.set_title(judul)
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitudo Ternormalisasi")
    ax.set_xlim(t_sub[0], t_sub[-1])
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=9.0)
    fig.tight_layout()
    fig.savefig(path_simpan, dpi=200)
    plt.close(fig)


def simpan_plot_spektrum_ambang(
    judul: str,
    freqs: np.ndarray,
    mag_awal: np.ndarray,
    mag_filter: np.ndarray,
    rata_mag: float,
    ambang: float,
    persen_dihapus: float,
    path_simpan: Path,
) -> None:
    """Menyimpan satu grafik spektrum magnitudo FFT terpisah dengan garis rata-rata dan ambang batas."""
    mask = freqs <= 4000.0
    f_sub = freqs[mask]
    m_awal = mag_awal[mask]
    m_fil = mag_filter[mask]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(
        f_sub,
        np.maximum(m_awal, 1e-3),
        color="#ef4444",
        alpha=0.52,
        linewidth=0.8,
        label="Spektrum Berderau |X[k]| (termasuk lantai noise)",
    )
    m_lolos = np.where(m_fil >= ambang, m_fil, np.nan)
    ax.vlines(
        f_sub[~np.isnan(m_lolos)],
        ambang,
        m_lolos[~np.isnan(m_lolos)],
        colors="#0f766e",
        alpha=0.88,
        linewidth=0.9,
        label=f"Komponen Lolos |X_fil[k]| >= tau ({persen_dihapus:.1f}% bin dihilangkan)",
    )
    ax.axhline(
        rata_mag,
        color="#334155",
        linestyle=":",
        linewidth=1.5,
        label=f"Rata-rata Magnitudo M_bar = {rata_mag:.2f}",
    )
    ax.axhline(
        ambang,
        color="#b91c1c",
        linestyle="--",
        linewidth=1.9,
        label=f"Ambang Batas tau = {GAMMA_HARD_UTAMA:.2f} * M_bar = {ambang:.2f}",
    )

    ax.set_title(judul)
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Magnitudo Spektrum |X[k]| (skala log)")
    ax.set_yscale("log")
    ax.set_xlim(0.0, 4000.0)
    ax.set_ylim(max(0.2, rata_mag * 0.03), float(np.max(m_awal)) * 2.5)
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=8.6)
    fig.tight_layout()
    fig.savefig(path_simpan, dpi=200)
    plt.close(fig)


def main() -> None:
    """Menjalankan simulasi lengkap penghilangan noise ucapan dengan FFT/IFFT mandiri."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    konfigurasi_gaya_plot()

    fft_lib = muat_library_fft()
    path_audio = DATA_DIR / "AUDIO - (Fast Fourier Transform) Ucapan Bersih.wav"
    fs, sinyal_penuh = fft_lib.baca_wav_mono(path_audio)
    sinyal_asli, indeks_mulai = fft_lib.ekstrak_segmen_energi_tertinggi(
        sinyal_penuh, panjang=PANJANG_FFT
    )
    rms_sinyal = float(np.sqrt(np.mean(sinyal_asli ** 2)))
    freqs = fft_lib.bin_frekuensi_fft(PANJANG_FFT, fs, satu_sisi=True)

    rng = np.random.default_rng(42)
    daftar_skenario = [
        {
            "nama": "Derau Mesin Kipas Angin",
            "kode": "Kipas Angin",
            "noise": bangkitkan_derau_kipas(PANJANG_FFT, fs, rms_sinyal, rng),
            "png_waktu": "VISUALISASI - (Fast Fourier Transform) Sinyal Waktu Denoising Derau Kipas.png",
            "png_spektrum": "VISUALISASI - (Fast Fourier Transform) Spektrum FFT dan Ambang Batas Derau Kipas.png",
        },
        {
            "nama": "Derau Lingkungan Ramai",
            "kode": "Lingkungan Ramai",
            "noise": bangkitkan_derau_keramaian(PANJANG_FFT, fs, rms_sinyal, rng),
            "png_waktu": "VISUALISASI - (Fast Fourier Transform) Sinyal Waktu Denoising Derau Keramaian.png",
            "png_spektrum": "VISUALISASI - (Fast Fourier Transform) Spektrum FFT dan Ambang Batas Derau Keramaian.png",
        },
    ]

    baris_laporan: List[Dict[str, Any]] = []
    print("=" * 96)
    print("IMPLEMENTASI PENGHILANGAN NOISE SINYAL SUARA DENGAN COOLEY-TUKEY RADIX-2 FFT MANDIRI")
    print(f"Audio: {path_audio.name} | f_s = {fs} Hz | N = {PANJANG_FFT} ({PANJANG_FFT / fs:.3f} s) | Mulai = {indeks_mulai / fs:.2f} s")
    print("=" * 96)

    for sken in daftar_skenario:
        sinyal_berderau = sinyal_asli + sken["noise"]

        # 1. Filtrasi Hard Thresholding utama (gamma = 1.35)
        hasil_hard = fft_lib.denoise_spektral_fft(
            sinyal_berderau,
            faktor_gamma=GAMMA_HARD_UTAMA,
            mode="hard",
            metode_fft="vectorized",
        )
        metrik_hard = fft_lib.evaluasi_denoising(
            sinyal_asli, sinyal_berderau, hasil_hard["sinyal_bersih"]
        )

        # 2. Filtrasi Soft Thresholding pembanding (gamma = 0.55)
        hasil_soft = fft_lib.denoise_spektral_fft(
            sinyal_berderau,
            faktor_gamma=GAMMA_SOFT_PEMBANDING,
            mode="soft",
            metode_fft="vectorized",
        )
        metrik_soft = fft_lib.evaluasi_denoising(
            sinyal_asli, sinyal_berderau, hasil_soft["sinyal_bersih"]
        )

        # Simpan audio berderau dan hasil filter (Hard Thresholding) ke outputs/
        fft_lib.simpan_wav_mono(
            OUTPUT_DIR / f"AUDIO - (Fast Fourier Transform) Berderau {sken['kode']}.wav",
            fs,
            sinyal_berderau,
        )
        fft_lib.simpan_wav_mono(
            OUTPUT_DIR / f"AUDIO - (Fast Fourier Transform) Hasil Filter {sken['kode']}.wav",
            fs,
            hasil_hard["sinyal_bersih"],
        )

        # Simpan 2 grafik terpisah untuk skenario ini
        simpan_plot_sinyal_waktu(
            judul=f"Domain Waktu Denoising FFT Mandiri — {sken['nama']} (N = {PANJANG_FFT})",
            fs=fs,
            sinyal_asli=sinyal_asli,
            sinyal_berderau=sinyal_berderau,
            sinyal_filter=hasil_hard["sinyal_bersih"],
            metrik=metrik_hard,
            path_simpan=VIS_DIR / sken["png_waktu"],
        )

        batas_bin = (PANJANG_FFT // 2) + 1
        mag_awal = np.abs(hasil_hard["spektrum_awal"][:batas_bin])
        mag_filter = np.abs(hasil_hard["spektrum_filter"][:batas_bin])
        simpan_plot_spektrum_ambang(
            judul=f"Spektrum FFT & Ambang Batas — {sken['nama']} (gamma = {GAMMA_HARD_UTAMA:.2f})",
            freqs=freqs,
            mag_awal=mag_awal,
            mag_filter=mag_filter,
            rata_mag=hasil_hard["rata_rata_magnitudo"],
            ambang=hasil_hard["ambang_batas"],
            persen_dihapus=hasil_hard["persen_bin_dihapus"],
            path_simpan=VIS_DIR / sken["png_spektrum"],
        )

        for mode_label, res, met in [
            ("Hard Thresholding", hasil_hard, metrik_hard),
            ("Soft Thresholding", hasil_soft, metrik_soft),
        ]:
            print(
                f"[{sken['nama']:<23} | {mode_label:<17}] "
                f"gamma={res['faktor_gamma']:.2f} | M_bar={res['rata_rata_magnitudo']:6.2f} | "
                f"tau={res['ambang_batas']:6.2f} | SNR: {met['snr_awal_db']:5.2f} -> {met['snr_akhir_db']:5.2f} dB "
                f"({met['delta_snr_db']:+5.2f} dB) | r: {met['korelasi_awal']:.3f}->{met['korelasi_akhir']:.3f} | "
                f"Bin dipotong: {res['persen_bin_dihapus']:5.1f}%"
            )
            baris_laporan.append(
                {
                    "skenario": sken["nama"],
                    "mode_threshold": mode_label,
                    "n_fft": PANJANG_FFT,
                    "fs_hz": fs,
                    "faktor_gamma": f"{res['faktor_gamma']:.2f}",
                    "rata_rata_magnitudo": f"{res['rata_rata_magnitudo']:.6f}",
                    "ambang_batas_tau": f"{res['ambang_batas']:.6f}",
                    "persen_bin_dihapus": f"{res['persen_bin_dihapus']:.2f}",
                    "snr_awal_db": f"{met['snr_awal_db']:.4f}",
                    "snr_akhir_db": f"{met['snr_akhir_db']:.4f}",
                    "delta_snr_db": f"{met['delta_snr_db']:.4f}",
                    "mse_awal": f"{met['mse_awal']:.6e}",
                    "mse_akhir": f"{met['mse_akhir']:.6e}",
                    "reduksi_mse_persen": f"{met['reduksi_mse_persen']:.2f}",
                    "korelasi_awal": f"{met['korelasi_awal']:.6f}",
                    "korelasi_akhir": f"{met['korelasi_akhir']:.6f}",
                }
            )

    path_csv = (
        OUTPUT_DIR
        / "LAPORAN - (Fast Fourier Transform) Evaluasi Penghilangan Noise Sinyal Suara.csv"
    )
    with path_csv.open("w", newline="", encoding="utf-8") as berkas:
        penulis = csv.DictWriter(berkas, fieldnames=list(baris_laporan[0].keys()))
        penulis.writeheader()
        penulis.writerows(baris_laporan)

    print("-" * 96)
    print(f"Laporan evaluasi CSV tersimpan di : {path_csv}")
    print(f"Visualisasi terpisah tersimpan di : {VIS_DIR}")


if __name__ == "__main__":
    main()
