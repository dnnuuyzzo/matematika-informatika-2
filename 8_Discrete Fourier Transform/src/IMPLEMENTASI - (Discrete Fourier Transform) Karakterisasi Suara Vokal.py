"""
Implementasi Karakterisasi Suara Vokal Menggunakan Discrete Fourier Transform (DFT).

Skrip ini memuat seluruh berkas audio WAV vokal (A, I, U, E, O serta berkas WAV
tambahan apa pun yang diletakkan di folder data/), mengekstrak segmen aktif
berenergi tertinggi sepanjang N = 1024 sampel, lalu menerapkan DFT mandiri dari
library internal untuk memperoleh spektrum amplitudo, spektrum fase, energi
ternormalisasi, frekuensi dominan, serta tiga puncak harmonik/forman teratas.

RUMUS MATEMATIS:
1. Forward DFT Berbasis Matriks:
   X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2*pi*k*n / N),   X = W @ x
2. Pemetaan Frekuensi & Resolusi:
   f_k = k * (f_s / N),   Delta_f = f_s / N,   f_Nyq = f_s / 2
   Pada f_s = 8000 Hz dan N = 1024 -> durasi T = 128 ms, Delta_f = 7.8125 Hz
3. Spektrum Amplitudo Satu Sisi:
   A[0] = |X[0]| / N,   A[k] = 2 * |X[k]| / N (0 < k < N/2)
4. Teorema Parseval:
   sum_{n=0}^{N-1} |x[n]|^2 = (1 / N) * sum_{k=0}^{N-1} |X[k]|^2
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

PANJANG_SEGMEN = 1024
BATAS_FREKUENSI_PLOT_HZ = 1500.0
URUTAN_VOKAL_UTAMA = ["Vokal A", "Vokal I", "Vokal U", "Vokal E", "Vokal O"]


def muat_library_dft():
    """Memuat modul LIBRARY - (Discrete Fourier Transform) Math Library.py dari folder lib/."""
    path_lib = LIB_DIR / "LIBRARY - (Discrete Fourier Transform) Math Library.py"
    spec = importlib.util.spec_from_file_location("dft_math_lib", path_lib)
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuat library DFT dari {path_lib}")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def ekstrak_label_berkas(path_wav: Path) -> str:
    """Menghasilkan label ringkas yang bersih dari nama berkas audio WAV."""
    nama = path_wav.stem
    awalan = "AUDIO - (Discrete Fourier Transform) "
    if nama.startswith(awalan):
        return nama[len(awalan) :].strip()
    return nama.strip()


def urutkan_berkas_audio(daftar_wav: List[Path]) -> List[Path]:
    """Mengurutkan berkas audio agar Vokal A, I, U, E, O tampil berurutan, disusul berkas lain."""
    prioritas = {label: idx for idx, label in enumerate(URUTAN_VOKAL_UTAMA)}
    return sorted(
        daftar_wav,
        key=lambda p: (prioritas.get(ekstrak_label_berkas(p), 999), p.name.lower()),
    )


def konfigurasi_gaya_plot() -> None:
    """Menyetel tipografi dan estetika grafik Matplotlib yang bersih dan terbaca."""
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.0,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#cbd5e1",
            "grid.linestyle": "--",
            "grid.alpha": 0.75,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
        }
    )


def simpan_plot_gelombang_waktu(hasil: Dict[str, Any], path_simpan: Path) -> None:
    """Menyimpan satu grafik domain waktu terpisah untuk segmen aktif sinyal vokal."""
    label = hasil["label"]
    fs = hasil["fs"]
    segmen = hasil["segmen"]
    waktu_ms = (np.arange(len(segmen), dtype=np.float64) / fs) * 1000.0

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(waktu_ms, segmen, color="#1d4ed8", linewidth=1.25, label=f"Segmen aktif {label}")
    ax.axhline(0.0, color="#64748b", linewidth=0.8, linestyle=":")
    ax.set_title(f"Gelombang Domain Waktu — {label} (N = {len(segmen)}, f_s = {fs} Hz)")
    ax.set_xlabel("Waktu Relatif dalam Segmen (ms)")
    ax.set_ylabel("Amplitudo Ternormalisasi")
    ax.set_xlim(0.0, waktu_ms[-1])
    ax.grid(True)

    info = (
        f"Mulai segmen: {hasil['mulai_detik']:.3f} s\n"
        f"RMS segmen: {hasil['rms']:.4f}\n"
        f"Energi waktu: {hasil['energi_waktu']:.4f}"
    )
    ax.text(
        0.98,
        0.96,
        info,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path_simpan, dpi=200)
    plt.close(fig)


def simpan_plot_spektrum_vokal(hasil: Dict[str, Any], path_simpan: Path) -> None:
    """Menyimpan satu grafik spektrum amplitudo DFT terpisah dengan anotasi 3 puncak teratas."""
    label = hasil["label"]
    freqs = hasil["freqs"]
    amps = hasil["amps"]
    puncak = hasil["puncak_teratas"]
    mask = freqs <= BATAS_FREKUENSI_PLOT_HZ

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(
        freqs[mask],
        amps[mask],
        color="#0f766e",
        linewidth=1.5,
        label="Spektrum Amplitudo Satu Sisi A[k]",
    )
    ax.fill_between(freqs[mask], 0.0, amps[mask], color="#14b8a6", alpha=0.16)

    warna_puncak = ["#dc2626", "#ea580c", "#7c3aed"]
    amp_maks = float(np.max(amps[mask])) if np.any(mask) else 1.0
    for idx, p in enumerate(puncak):
        if p["frekuensi_hz"] > BATAS_FREKUENSI_PLOT_HZ:
            continue
        warna = warna_puncak[idx % len(warna_puncak)]
        ax.scatter(
            [p["frekuensi_hz"]],
            [p["amplitudo"]],
            color=warna,
            s=52,
            zorder=5,
            label=f"Puncak {idx + 1}: {p['frekuensi_hz']:.1f} Hz (A = {p['amplitudo']:.4f})",
        )
        offset_y = 10 + (idx % 2) * 14
        ax.annotate(
            f"{p['frekuensi_hz']:.1f} Hz",
            xy=(p["frekuensi_hz"], p["amplitudo"]),
            xytext=(8, offset_y),
            textcoords="offset points",
            fontsize=9.0,
            fontweight="bold",
            color=warna,
            arrowprops={"arrowstyle": "->", "color": warna, "lw": 0.9},
        )

    ax.set_title(
        f"Spektrum Amplitudo DFT Mandiri — {label} "
        f"(N = {hasil['n']}, Delta_f = {hasil['delta_f']:.4f} Hz)"
    )
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Amplitudo A[k] = 2|X[k]| / N")
    ax.set_xlim(0.0, BATAS_FREKUENSI_PLOT_HZ)
    ax.set_ylim(0.0, amp_maks * 1.24)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.2)
    fig.tight_layout()
    fig.savefig(path_simpan, dpi=200)
    plt.close(fig)


def simpan_plot_perbandingan_spektrum(daftar_hasil: List[Dict[str, Any]], path_simpan: Path) -> None:
    """Menyimpan grafik overlay perbandingan spektrum amplitudo lima huruf vokal."""
    palet = {
        "Vokal A": ("#dc2626", "-"),
        "Vokal I": ("#2563eb", "-"),
        "Vokal U": ("#16a34a", "-"),
        "Vokal E": ("#d97706", "--"),
        "Vokal O": ("#7c3aed", "-."),
    }

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    amp_global = 0.0
    for item in daftar_hasil:
        if item["label"] not in palet:
            continue
        freqs = item["freqs"]
        amps = item["amps"]
        mask = freqs <= BATAS_FREKUENSI_PLOT_HZ
        amp_global = max(amp_global, float(np.max(amps[mask])))
        warna, gaya = palet[item["label"]]
        ax.plot(
            freqs[mask],
            amps[mask],
            color=warna,
            linestyle=gaya,
            linewidth=1.6,
            alpha=0.9,
            label=f"{item['label']} (f_dom = {item['f_dominan']:.1f} Hz)",
        )

    ax.set_title("Perbandingan Spektrum Amplitudo DFT Lima Huruf Vokal (0 - 1500 Hz)")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Amplitudo A[k] = 2|X[k]| / N")
    ax.set_xlim(0.0, BATAS_FREKUENSI_PLOT_HZ)
    ax.set_ylim(0.0, amp_global * 1.18)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path_simpan, dpi=200)
    plt.close(fig)


def simpan_plot_bar_frekuensi_dominan(daftar_hasil: List[Dict[str, Any]], path_simpan: Path) -> None:
    """Menyimpan diagram batang perbandingan frekuensi dominan seluruh sampel vokal."""
    label_x = [item["label"] for item in daftar_hasil]
    nilai_f = [item["f_dominan"] for item in daftar_hasil]
    warna_batang = ["#dc2626", "#2563eb", "#16a34a", "#d97706", "#7c3aed", "#0891b2"]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    batang = ax.bar(
        label_x,
        nilai_f,
        color=[warna_batang[i % len(warna_batang)] for i in range(len(label_x))],
        width=0.56,
        edgecolor="#1e293b",
        linewidth=0.9,
    )

    f_maks = max(nilai_f) if nilai_f else 100.0
    for rect, item in zip(batang, daftar_hasil):
        tinggi = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            tinggi + f_maks * 0.025,
            f"{tinggi:.1f} Hz\n(A={item['amp_dominan']:.3f})",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_title(
        f"Perbandingan Frekuensi Dominan Hasil DFT Mandiri (N = {PANJANG_SEGMEN})"
    )
    ax.set_xlabel("Sampel Suara Vokal")
    ax.set_ylabel("Frekuensi Dominan (Hz)")
    ax.set_ylim(0.0, f_maks * 1.24)
    ax.grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(path_simpan, dpi=200)
    plt.close(fig)


def simpan_laporan_csv(daftar_hasil: List[Dict[str, Any]], path_csv: Path) -> None:
    """Menyimpan tabel ringkasan karakterisasi seluruh berkas audio ke format CSV."""
    kolom = [
        "label",
        "nama_berkas",
        "fs_hz",
        "n_sampel",
        "delta_f_hz",
        "mulai_segmen_detik",
        "rms_segmen",
        "frekuensi_dominan_hz",
        "amplitudo_dominan",
        "fase_dominan_rad",
        "puncak_1_hz",
        "puncak_2_hz",
        "puncak_3_hz",
        "energi_waktu",
        "energi_frekuensi",
        "selisih_parseval",
        "galat_simetri_konjugat",
    ]
    with path_csv.open("w", newline="", encoding="utf-8") as berkas:
        penulis = csv.DictWriter(berkas, fieldnames=kolom)
        penulis.writeheader()
        for item in daftar_hasil:
            puncak = item["puncak_teratas"]
            penulis.writerow(
                {
                    "label": item["label"],
                    "nama_berkas": item["nama_berkas"],
                    "fs_hz": item["fs"],
                    "n_sampel": item["n"],
                    "delta_f_hz": f"{item['delta_f']:.6f}",
                    "mulai_segmen_detik": f"{item['mulai_detik']:.6f}",
                    "rms_segmen": f"{item['rms']:.6f}",
                    "frekuensi_dominan_hz": f"{item['f_dominan']:.4f}",
                    "amplitudo_dominan": f"{item['amp_dominan']:.6f}",
                    "fase_dominan_rad": f"{item['fase_dominan']:.6f}",
                    "puncak_1_hz": f"{puncak[0]['frekuensi_hz']:.4f}" if len(puncak) > 0 else "",
                    "puncak_2_hz": f"{puncak[1]['frekuensi_hz']:.4f}" if len(puncak) > 1 else "",
                    "puncak_3_hz": f"{puncak[2]['frekuensi_hz']:.4f}" if len(puncak) > 2 else "",
                    "energi_waktu": f"{item['energi_waktu']:.8f}",
                    "energi_frekuensi": f"{item['energi_frekuensi']:.8f}",
                    "selisih_parseval": f"{item['selisih_parseval']:.3e}",
                    "galat_simetri_konjugat": f"{item['galat_simetri']:.3e}",
                }
            )


def main() -> None:
    """Menjalankan alur lengkap karakterisasi suara vokal berbasis DFT mandiri."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    konfigurasi_gaya_plot()

    dft_lib = muat_library_dft()
    daftar_wav = urutkan_berkas_audio(list(DATA_DIR.glob("*.wav")))
    if not daftar_wav:
        raise FileNotFoundError(f"Tidak ditemukan berkas .wav di {DATA_DIR}")

    daftar_hasil: List[Dict[str, Any]] = []
    print("=" * 82)
    print("KARAKTERISASI SUARA VOKAL MENGGUNAKAN DISCRETE FOURIER TRANSFORM (DFT) MANDIRI")
    print("=" * 82)

    for path_wav in daftar_wav:
        label = ekstrak_label_berkas(path_wav)
        fs, sinyal_penuh = dft_lib.baca_wav_mono(path_wav)

        # Ekstraksi segmen aktif N = 1024 sampel berenergi tertinggi secara langsung
        segmen, indeks_mulai = dft_lib.ekstrak_segmen_aktif(
            sinyal_penuh, panjang_segmen=PANJANG_SEGMEN, hapus_dc=True
        )

        # Perhitungan DFT mandiri X = W @ x (tanpa np.fft / scipy.fft)
        X = dft_lib.dft_matrix(segmen)
        freqs = dft_lib.bin_frekuensi(PANJANG_SEGMEN, fs, satu_sisi=True)
        amps = dft_lib.spektrum_amplitudo(X)
        fase = dft_lib.spektrum_fase(X, satu_sisi=True, ambang_magnitudo=1e-6)
        delta_f = dft_lib.resolusi_frekuensi(PANJANG_SEGMEN, fs)

        # Ekstraksi 3 puncak frekuensi teratas yang terpisah minimal 60 Hz (pitch & forman)
        puncak_teratas = dft_lib.ekstrak_puncak_frekuensi(
            freqs, amps, jumlah_puncak=3, f_min=60.0, f_max=2500.0, jarak_min_hz=60.0
        )
        f_dom = puncak_teratas[0]["frekuensi_hz"]
        amp_dom = puncak_teratas[0]["amplitudo"]
        bin_dom = int(puncak_teratas[0]["bin"])
        fase_dom = float(fase[bin_dom])

        parseval = dft_lib.verifikasi_parseval(segmen, X, tol=1e-9)
        simetri = dft_lib.verifikasi_simetri_konjugat(X, tol=1e-9)
        rms = float(np.sqrt(np.mean(segmen ** 2)))

        entri = {
            "label": label,
            "nama_berkas": path_wav.name,
            "fs": fs,
            "n": PANJANG_SEGMEN,
            "delta_f": delta_f,
            "mulai_detik": indeks_mulai / float(fs),
            "rms": rms,
            "segmen": segmen,
            "freqs": freqs,
            "amps": amps,
            "fase": fase,
            "f_dominan": f_dom,
            "amp_dominan": amp_dom,
            "fase_dominan": fase_dom,
            "puncak_teratas": puncak_teratas,
            "energi_waktu": parseval["energi_waktu"],
            "energi_frekuensi": parseval["energi_frekuensi"],
            "selisih_parseval": parseval["selisih_absolut"],
            "galat_simetri": simetri["galat_maksimum"],
        }
        daftar_hasil.append(entri)

        ringkas_puncak = ", ".join(
            f"{p['frekuensi_hz']:.1f} Hz ({p['amplitudo']:.4f})" for p in puncak_teratas
        )
        print(
            f"[{label:<8}] f_s={fs} Hz | Delta_f={delta_f:.4f} Hz | "
            f"f_dom={f_dom:6.1f} Hz | Puncak: {ringkas_puncak} | "
            f"Parseval_err={parseval['selisih_absolut']:.2e}"
        )

    path_csv = OUTPUT_DIR / "LAPORAN - (Discrete Fourier Transform) Karakterisasi Suara Vokal.csv"
    simpan_laporan_csv(daftar_hasil, path_csv)

    peta_hasil = {item["label"]: item for item in daftar_hasil}
    if "Vokal A" in peta_hasil:
        simpan_plot_gelombang_waktu(
            peta_hasil["Vokal A"],
            VIS_DIR / "VISUALISASI - (Discrete Fourier Transform) Gelombang Waktu Vokal A.png",
        )
        simpan_plot_spektrum_vokal(
            peta_hasil["Vokal A"],
            VIS_DIR / "VISUALISASI - (Discrete Fourier Transform) Spektrum DFT Vokal A.png",
        )
    if "Vokal I" in peta_hasil:
        simpan_plot_gelombang_waktu(
            peta_hasil["Vokal I"],
            VIS_DIR / "VISUALISASI - (Discrete Fourier Transform) Gelombang Waktu Vokal I.png",
        )
        simpan_plot_spektrum_vokal(
            peta_hasil["Vokal I"],
            VIS_DIR / "VISUALISASI - (Discrete Fourier Transform) Spektrum DFT Vokal I.png",
        )

    simpan_plot_perbandingan_spektrum(
        daftar_hasil,
        VIS_DIR / "VISUALISASI - (Discrete Fourier Transform) Spektrum Perbandingan Lima Vokal.png",
    )
    simpan_plot_bar_frekuensi_dominan(
        daftar_hasil,
        VIS_DIR
        / "VISUALISASI - (Discrete Fourier Transform) Perbandingan Frekuensi Dominan Vokal.png",
    )

    print("-" * 82)
    print(f"Laporan CSV tersimpan di : {path_csv}")
    print(f"Visualisasi tersimpan di : {VIS_DIR}")


if __name__ == "__main__":
    main()
