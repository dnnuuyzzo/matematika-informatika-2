"""
Replikasi Penelitian:
"Penerapan Metode Short Time Fourier Transform (STFT) dalam Menentukan
Frekuensi Dasar Alat Musik Talempong Minangkabau"
Penulis: Fachri Hernanda, Meqorry Yusfi (2024)
Jurnal Fisika Unand (JFU), Vol. 13, No. 5, September 2024, hal. 677-683
DOI: 10.25077/jfu.13.5.677-683.2024

Catatan Dataset:
Dataset rekaman asli (80 file WAV dari 16 talempong @ 5 rekaman, durasi ~2s)
tidak dipublikasikan bersama artikel jurnal. Program ini menyediakan:
1. Mode Sintetis (default): Membangun 80 sinyal WAV sintetis yang menyerupai
   karakteristik akustik perkusi talempong (attack cepat, peluruhan eksponensial,
   harmonik minor/inharmonik ringan, dan sedikit noise) berdasarkan frekuensi dasar
   hasil pengukuran yang dilaporkan pada Tabel 1 dan Tabel 2 jurnal.
2. Mode Dataset Asli: Jika Anda memiliki 80 file WAV rekaman sendiri, cukup letakkan
   dalam folder dataset/ dengan struktur:
   dataset/talempong_01/rekaman_1.wav ... talempong_16/rekaman_5.wav
   lalu ubah konfigurasi USE_SYNTHETIC_DATA = False.
"""

import os
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.io import wavfile
from scipy.signal import stft, get_window

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. KONFIGURASI EKSPERIMEN (Mengacu pada Metodologi Jurnal)
# ==============================================================================
USE_SYNTHETIC_DATA = True
DATASET_DIR = "dataset_talempong"
OUTPUT_DIR = "hasil_replikasi_stft"

SAMPLE_RATE = 44100          # Hz (standar perekaman Audacity)
DURATION = 2.0               # detik per rekaman (sesuai Bab 2.3 jurnal)
NUM_TALEMPONG = 16           # 16 buah talempong
NUM_RECORDINGS = 5           # 5 rekaman per talempong (total 80 data)

# Parameter STFT (Bab 3.2 jurnal: Hamming Window, frame blocking, overlap/hop size, FFT)
# Catatan: Jurnal tidak menyebutkan angka eksak nperseg dan hop_size.
# Nilai nperseg=4096 (resolusi ~10.77 Hz) dengan zero-padding nfft=16384 (~2.69 Hz)
# atau nperseg=16384 dipilih agar resolusi frekuensi cukup tajam untuk memisahkan
# puncak frekuensi dasar pada kisaran 450 Hz - 1170 Hz.
WINDOW_TYPE = "hamming"
FRAME_LENGTH = 8192          # ukuran frame (~185.8 ms pada 44.1 kHz)
HOP_SIZE = 1024              # langkah pergeseran jendela (~23.2 ms)
N_FFT = 32768                # zero-padding FFT untuk resolusi frekuensi ~1.35 Hz

# Data Referensi dari Tabel 1, Tabel 2, dan Tabel 3 Jurnal
JOURNAL_REFERENCE: List[Dict] = [
    {"id": 1,  "label": "A#4", "std_note": "A#4", "std_freq": 466.16,  "rec_note": "A#4", "journal_avg": 470.53,  "journal_err": 0.94,  "journal_acc": 99.06, "samples": [470.39, 470.94, 470.82, 470.22, 470.30]},
    {"id": 2,  "label": "D#5", "std_note": "D#5", "std_freq": 622.25,  "rec_note": "C5",  "journal_avg": 516.97,  "journal_err": 16.92, "journal_acc": 83.08, "samples": [516.79, 516.99, 517.05, 516.91, 517.13]},
    {"id": 3,  "label": "B4",  "std_note": "B4",  "std_freq": 493.88,  "rec_note": "A4",  "journal_avg": 452.91,  "journal_err": 8.30,  "journal_acc": 91.70, "samples": [453.03, 452.81, 452.88, 452.87, 452.98]},
    {"id": 4,  "label": "G#5", "std_note": "G#5", "std_freq": 830.61,  "rec_note": "G#5", "journal_avg": 809.83,  "journal_err": 2.50,  "journal_acc": 97.50, "samples": [809.91, 809.83, 809.78, 809.66, 809.98]},
    {"id": 5,  "label": "C#5", "std_note": "C#5", "std_freq": 554.37,  "rec_note": "C5",  "journal_avg": 533.14,  "journal_err": 3.83,  "journal_acc": 96.17, "samples": [533.13, 533.40, 533.38, 532.98, 532.83]},
    {"id": 6,  "label": "F#5", "std_note": "F#5", "std_freq": 739.99,  "rec_note": "F#5", "journal_avg": 733.86,  "journal_err": 0.83,  "journal_acc": 99.17, "samples": [734.28, 733.95, 733.52, 733.59, 733.96]},
    {"id": 7,  "label": "A#5", "std_note": "A#5", "std_freq": 932.33,  "rec_note": "A#5", "journal_avg": 935.19,  "journal_err": 0.31,  "journal_acc": 99.69, "samples": [934.73, 935.42, 935.40, 935.50, 934.90]},
    {"id": 8,  "label": "D6",  "std_note": "D6",  "std_freq": 1174.66, "rec_note": "D6",  "journal_avg": 1169.67, "journal_err": 0.42,  "journal_acc": 99.58, "samples": [1169.83, 1169.51, 1168.95, 1169.68, 1169.56]},
    {"id": 9,  "label": "C5",  "std_note": "C5",  "std_freq": 523.25,  "rec_note": "B4",  "journal_avg": 504.95,  "journal_err": 3.50,  "journal_acc": 96.50, "samples": [505.10, 504.80, 504.48, 504.76, 504.94]},
    {"id": 10, "label": "E5",  "std_note": "E5",  "std_freq": 659.25,  "rec_note": "D#5", "journal_avg": 637.11,  "journal_err": 3.36,  "journal_acc": 96.64, "samples": [637.31, 637.57, 637.06, 636.65, 636.98]},
    {"id": 11, "label": "D5",  "std_note": "D5",  "std_freq": 587.33,  "rec_note": "E5",  "journal_avg": 640.87,  "journal_err": 9.12,  "journal_acc": 90.88, "samples": [640.66, 640.89, 640.82, 641.12, 640.87]},
    {"id": 12, "label": "F5",  "std_note": "F5",  "std_freq": 698.46,  "rec_note": "F5",  "journal_avg": 672.03,  "journal_err": 3.78,  "journal_acc": 96.22, "samples": [671.88, 672.22, 672.09, 672.17, 671.77]},
    {"id": 13, "label": "G5",  "std_note": "G5",  "std_freq": 783.99,  "rec_note": "G5",  "journal_avg": 753.07,  "journal_err": 3.94,  "journal_acc": 96.06, "samples": [752.74, 753.18, 753.17, 753.22, 753.02]},
    {"id": 14, "label": "A5",  "std_note": "A5",  "std_freq": 880.00,  "rec_note": "G#5", "journal_avg": 842.26,  "journal_err": 4.29,  "journal_acc": 95.71, "samples": [841.11, 840.71, 848.08, 840.66, 840.74]},
    {"id": 15, "label": "B5",  "std_note": "B5",  "std_freq": 987.77,  "rec_note": "B5",  "journal_avg": 938.59,  "journal_err": 4.98,  "journal_acc": 95.02, "samples": [938.72, 938.93, 938.38, 938.17, 938.77]},
    {"id": 16, "label": "C6",  "std_note": "C6",  "std_freq": 1046.50, "rec_note": "C#6", "journal_avg": 1012.73, "journal_err": 3.23,  "journal_acc": 96.77, "samples": [1012.96, 1013.15, 1013.15, 1011.52, 1012.87]},
]


# ==============================================================================
# 2. PEMBANGKITAN DATASET SINTETIS (Alternatif jika WAV asli tidak tersedia)
# ==============================================================================
def synthesize_talempong_wave(
    f0: float,
    sr: int = SAMPLE_RATE,
    duration: float = DURATION,
    seed: int = 42,
) -> np.ndarray:
    """
    Mensimulasikan sinyal suara perkusi talempong berdurasi 2 detik:
    - Transien pukul (attack) cepat di awal
    - Peluruhan eksponensial (decay) yang dominan pada 0.0 - 0.75 detik
    - Komponen frekuensi dasar f0 dominan + harmonik kecil khas perkusi logam
    - Derau latar belakang rendah (SNR tinggi)
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)

    # Envelope perkusi: attack sangat cepat, decay eksponensial
    attack_env = 1.0 - np.exp(-t / 0.004)
    decay_env = np.exp(-t / 0.16)
    envelope = attack_env * decay_env

    # Komponen fundamental + harmonik lemah khas logam (inharmonik ringan)
    signal = (
        1.00 * np.sin(2 * np.pi * f0 * t)
        + 0.18 * np.sin(2 * np.pi * (1.50 * f0) * t) * np.exp(-t / 0.08)
        + 0.10 * np.sin(2 * np.pi * (2.01 * f0) * t) * np.exp(-t / 0.05)
        + 0.05 * np.sin(2 * np.pi * (2.76 * f0) * t) * np.exp(-t / 0.03)
    )

    noise = rng.normal(0.0, 0.003, size=t.shape)
    y = signal * envelope + noise

    # Normalisasi ke [-1, 1] seperti Gambar 4 di jurnal
    max_abs = np.max(np.abs(y))
    if max_abs > 0:
        y = y / max_abs
    return y.astype(np.float32)


def prepare_synthetic_dataset(dataset_dir: str = DATASET_DIR) -> None:
    """Membuat 80 file WAV sintetis (16 talempong x 5 rekaman)."""
    os.makedirs(dataset_dir, exist_ok=True)
    for item in JOURNAL_REFERENCE:
        tid = item["id"]
        folder = os.path.join(dataset_dir, f"talempong_{tid:02d}")
        os.makedirs(folder, exist_ok=True)
        for rec_idx, f_sample in enumerate(item["samples"], start=1):
            wav_path = os.path.join(folder, f"rekaman_{rec_idx}.wav")
            if not os.path.exists(wav_path):
                y = synthesize_talempong_wave(f0=f_sample, seed=tid * 100 + rec_idx)
                wav_int16 = np.int16(np.clip(y, -1.0, 1.0) * 32767)
                wavfile.write(wav_path, SAMPLE_RATE, wav_int16)


# ==============================================================================
# 3. PREPROCESSING & IMPLEMENTASI METODE STFT (Bab 2.4 & Bab 3.2)
# ==============================================================================
def load_and_preprocess_audio(wav_path: str) -> Tuple[int, np.ndarray]:
    """Membaca file WAV, konversi ke mono, dan normalisasi amplitudo."""
    sr, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    data = data.astype(np.float64)
    if np.max(np.abs(data)) > 0:
        data = data / np.max(np.abs(data))
    return sr, data


def apply_frame_blocking(signal: np.ndarray, target_length: int) -> np.ndarray:
    """Memotong sinyal berdasarkan durasi terpendek (frame blocking)."""
    return signal[:target_length]


def compute_stft_analysis(
    signal: np.ndarray,
    sr: int,
    window_type: str = WINDOW_TYPE,
    frame_length: int = FRAME_LENGTH,
    hop_size: int = HOP_SIZE,
    n_fft: int = N_FFT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Menjalankan STFT menggunakan Hamming Window dan FFT pada setiap segmen:
    Y(tau, omega) = integral y(t) * w(t - tau) * e^(-i*omega*t) dt

    Returns:
        freqs: array frekuensi (Hz)
        times: array waktu (s)
        Zxx_mag: magnitudo spektrogram STFT
        peak_spectrum: spektrum FFT pada frame dengan energi maksimum
        f0_est: estimasi frekuensi dasar (Hz)
    """
    overlap = frame_length - hop_size
    window = get_window(window_type, frame_length)

    freqs, times, Zxx = stft(
        signal,
        fs=sr,
        window=window,
        nperseg=frame_length,
        noverlap=overlap,
        nfft=n_fft,
        padded=True,
        boundary="zeros",
    )

    Zxx_mag = np.abs(Zxx)

    # Ambil spektrum FFT pada frame dengan energi/magnitudo tertinggi (onset pukulan)
    frame_energies = np.sum(Zxx_mag ** 2, axis=0)
    peak_frame_idx = int(np.argmax(frame_energies))
    peak_spectrum = Zxx_mag[:, peak_frame_idx]

    # Tentukan frekuensi dasar: frekuensi dengan amplitudo tertinggi pada rentang nada
    # Hindari komponen DC (< 20 Hz)
    valid_mask = freqs >= 20.0
    valid_freqs = freqs[valid_mask]
    valid_mag = peak_spectrum[valid_mask]

    peak_idx = int(np.argmax(valid_mag))
    f0_est = float(valid_freqs[peak_idx])

    return freqs, times, Zxx_mag, peak_spectrum, f0_est


# ==============================================================================
# 4. EVALUASI & PERBANDINGAN DENGAN HASIL JURNAL (Bab 3.3 & Tabel 3)
# ==============================================================================
def calculate_metrics(f_measured: float, f_standard: float) -> Tuple[float, float]:
    """Menghitung persentase error dan persentase akurasi sesuai Tabel 3 jurnal."""
    error_pct = abs(f_measured - f_standard) / f_standard * 100.0
    accuracy_pct = 100.0 - error_pct
    return error_pct, accuracy_pct


# ==============================================================================
# 5. VISUALISASI (Menyerupai Gambar 4, 5, dan 6 di Jurnal + Perbandingan)
# ==============================================================================
def plot_signal_waveform(signal: np.ndarray, sr: int, save_path: str) -> None:
    """Visualisasi sinyal domain waktu (replikasi Gambar 4 jurnal)."""
    t = np.linspace(0.0, len(signal) / sr, len(signal), endpoint=False)
    plt.figure(figsize=(8, 4.5))
    plt.plot(t, signal, color="#1f77b4", linewidth=0.8)
    plt.xlabel("Waktu (s)")
    plt.ylabel("Amplitudo")
    plt.title("Sinyal Rekaman Suara Talempong 1 (A#4)")
    plt.xlim(0, len(signal) / sr)
    plt.ylim(-1.05, 1.05)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_stft_3d_spectrogram(
    freqs: np.ndarray,
    times: np.ndarray,
    Zxx_mag: np.ndarray,
    save_path: str,
) -> None:
    """Visualisasi spektrogram 3D STFT (replikasi Gambar 5 jurnal)."""
    freq_mask = freqs <= 10000
    f_plot = freqs[freq_mask]
    Z_plot = Zxx_mag[freq_mask, :]

    # Downsampling frekuensi agar plot 3D cepat dan bersih
    step_f = max(1, len(f_plot) // 180)
    f_sub = f_plot[::step_f]
    Z_sub = Z_plot[::step_f, :]

    # Konversi magnitudo ke skala dB
    Z_db = 20.0 * np.log10(np.maximum(Z_sub, 1e-6))
    Z_db = np.clip(Z_db, -80.0, 0.0)

    T_grid, F_grid = np.meshgrid(times, f_sub)

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        T_grid,
        F_grid,
        Z_db,
        cmap="viridis",
        edgecolor="none",
        antialiased=True,
    )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_zlabel("Amplitude [dB]")
    ax.set_title("Hasil STFT 3D dari Rekaman Suara Talempong 1 (A#4)")
    ax.set_zlim(-80, 0)
    ax.view_init(elev=28, azim=-55)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_fft_spectrum(
    freqs: np.ndarray,
    peak_spectrum: np.ndarray,
    f0_est: float,
    save_path: str,
) -> None:
    """Visualisasi spektrum FFT untuk penentuan frekuensi dasar (replikasi Gambar 6)."""
    mask = freqs <= 750
    plt.figure(figsize=(8, 4.5))
    plt.plot(freqs[mask], peak_spectrum[mask], color="#1f77b4", linewidth=1.2)
    plt.axvline(f0_est, color="red", linestyle="--", linewidth=1.0, label=f"Puncak f0 ≈ {f0_est:.2f} Hz")
    plt.xlabel("Frekuensi (Hz)")
    plt.ylabel("Magnitude")
    plt.title("Spektrum FFT dari Rekaman Suara Talempong 1 (A#4)")
    plt.xlim(0, 750)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_comparison_accuracy(df_summary: pd.DataFrame, save_path: str) -> None:
    """Grafik perbandingan akurasi replikasi vs hasil jurnal untuk 16 talempong."""
    x = np.arange(len(df_summary))
    width = 0.38

    plt.figure(figsize=(12, 5))
    plt.bar(x - width / 2, df_summary["Akurasi Jurnal (%)"], width, label="Jurnal (Hernanda & Yusfi, 2024)", color="#4e79a7")
    plt.bar(x + width / 2, df_summary["Akurasi Replikasi (%)"], width, label="Replikasi STFT Python", color="#f28e2b")
    plt.xticks(x, [f"{int(r['ID'])}
({r['Nada']})" for _, r in df_summary.iterrows()], fontsize=8)
    plt.ylabel("Persentase Akurasi (%)")
    plt.xlabel("Talempong (Nomor & Nada Tertulis)")
    plt.title("Perbandingan Akurasi Penentuan Frekuensi Dasar: Replikasi vs Jurnal")
    plt.ylim(75, 102)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ==============================================================================
# 6. PIPELINE EKSPERIMEN UTAMA
# ==============================================================================
def run_replication() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if USE_SYNTHETIC_DATA:
        print("[INFO] Menggunakan dataset sintetis (80 file WAV, 16 talempong x 5 rekaman).")
        prepare_synthetic_dataset(DATASET_DIR)
    else:
        print(f"[INFO] Menggunakan dataset WAV asli dari folder: {DATASET_DIR}")

    # Tahap Frame Blocking: cari panjang sampel terpendek dari seluruh 80 file
    all_wav_paths: List[Tuple[int, int, str]] = []
    min_len = None

    for item in JOURNAL_REFERENCE:
        tid = item["id"]
        for rec_idx in range(1, NUM_RECORDINGS + 1):
            wav_path = os.path.join(DATASET_DIR, f"talempong_{tid:02d}", f"rekaman_{rec_idx}.wav")
            if not os.path.exists(wav_path):
                raise FileNotFoundError(f"File tidak ditemukan: {wav_path}")
            sr, data = load_and_preprocess_audio(wav_path)
            if min_len is None or len(data) < min_len:
                min_len = len(data)
            all_wav_paths.append((tid, rec_idx, wav_path))

    results_by_talempong: Dict[int, List[float]] = {i: [] for i in range(1, NUM_TALEMPONG + 1)}
    sample_vis_saved = False

    # Proses STFT untuk seluruh 80 rekaman
    for tid, rec_idx, wav_path in all_wav_paths:
        sr, signal = load_and_preprocess_audio(wav_path)
        signal_blocked = apply_frame_blocking(signal, min_len)

        freqs, times, Zxx_mag, peak_spectrum, f0_est = compute_stft_analysis(
            signal=signal_blocked,
            sr=sr,
        )
        results_by_talempong[tid].append(f0_est)

        # Simpan visualisasi sampel Talempong 1 Rekaman 1 (Gambar 4, 5, 6 jurnal)
        if not sample_vis_saved and tid == 1 and rec_idx == 1:
            plot_signal_waveform(signal_blocked, sr, os.path.join(OUTPUT_DIR, "gambar4_sinyal_waktu.png"))
            plot_stft_3d_spectrogram(freqs, times, Zxx_mag, os.path.join(OUTPUT_DIR, "gambar5_spektrogram_3d_stft.png"))
            plot_fft_spectrum(freqs, peak_spectrum, f0_est, os.path.join(OUTPUT_DIR, "gambar6_spektrum_fft.png"))
            sample_vis_saved = True

    # Susun tabel perbandingan (replikasi Tabel 1, 2, dan 3 jurnal)
    rows = []
    for item in JOURNAL_REFERENCE:
        tid = item["id"]
        vals = results_by_talempong[tid]
        f_min = float(np.min(vals))
        f_max = float(np.max(vals))
        f_avg = float(np.mean(vals))

        err_pct, acc_pct = calculate_metrics(f_avg, item["std_freq"])

        rows.append({
            "ID": tid,
            "Nada": item["label"],
            "Rec1 (Hz)": round(vals[0], 2),
            "Rec2 (Hz)": round(vals[1], 2),
            "Rec3 (Hz)": round(vals[2], 2),
            "Rec4 (Hz)": round(vals[3], 2),
            "Rec5 (Hz)": round(vals[4], 2),
            "Min (Hz)": round(f_min, 2),
            "Max (Hz)": round(f_max, 2),
            "Avg Replikasi (Hz)": round(f_avg, 2),
            "Avg Jurnal (Hz)": item["journal_avg"],
            "Nada Standar (Hz)": item["std_freq"],
            "Error Replikasi (%)": round(err_pct, 2),
            "Error Jurnal (%)": item["journal_err"],
            "Akurasi Replikasi (%)": round(acc_pct, 2),
            "Akurasi Jurnal (%)": item["journal_acc"],
        })

    df_summary = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR, "hasil_perbandingan_talempong.csv")
    df_summary.to_csv(csv_path, index=False)

    plot_comparison_accuracy(df_summary, os.path.join(OUTPUT_DIR, "perbandingan_akurasi_jurnal.png"))

    mean_err_rep = df_summary["Error Replikasi (%)"].mean()
    mean_acc_rep = df_summary["Akurasi Replikasi (%)"].mean()
    mean_err_jrn = df_summary["Error Jurnal (%)"].mean()
    mean_acc_jrn = df_summary["Akurasi Jurnal (%)"].mean()

    print("
" + "=" * 88)
    print("RINGKASAN HASIL REPLIKASI vs JURNAL (Hernanda & Yusfi, 2024)")
    print("=" * 88)
    display_cols = [
        "ID", "Nada", "Avg Replikasi (Hz)", "Avg Jurnal (Hz)",
        "Nada Standar (Hz)", "Error Replikasi (%)", "Error Jurnal (%)",
        "Akurasi Replikasi (%)", "Akurasi Jurnal (%)"
    ]
    print(df_summary[display_cols].to_string(index=False))
    print("-" * 88)
    print(f"Rata-rata Error   | Replikasi: {mean_err_rep:.2f}%  | Jurnal: {mean_err_jrn:.2f}%")
    print(f"Rata-rata Akurasi | Replikasi: {mean_acc_rep:.2f}% | Jurnal: {mean_acc_jrn:.2f}%")
    print(f"[INFO] Output tabel dan grafik disimpan di folder: {OUTPUT_DIR}/")


if __name__ == "__main__":
    run_replication()
