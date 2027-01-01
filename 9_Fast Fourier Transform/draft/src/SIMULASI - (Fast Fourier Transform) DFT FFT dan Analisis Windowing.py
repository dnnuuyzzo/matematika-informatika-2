import importlib
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

fft_lib = importlib.import_module("LIBRARY - (Fast Fourier Transform) Math Library")
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def generate_tone(freq_hz: float, sample_rate: int, duration: float, harmonics=None,
                  vibrato_hz: float = 0.0, vibrato_depth_hz: float = 0.0) -> np.ndarray:
    t = np.arange(int(sample_rate * duration), dtype=np.float64) / sample_rate
    harmonics = harmonics or {1: 1.0}
    if vibrato_hz > 0.0 and vibrato_depth_hz > 0.0:
        phase = 2.0 * math.pi * freq_hz * t + (vibrato_depth_hz / vibrato_hz) * np.sin(2.0 * math.pi * vibrato_hz * t)
    else:
        phase = 2.0 * math.pi * freq_hz * t
    sig = np.zeros_like(t)
    for h, amp in harmonics.items():
        sig += amp * np.sin(h * phase)
    return sig


def freq_to_note(freq_hz: float) -> tuple[str, float]:
    midi_f = 69.0 + 12.0 * math.log2(max(freq_hz, 1e-6) / 440.0)
    midi_r = int(round(midi_f))
    return f"{NOTES[midi_r % 12]}{(midi_r // 12) - 1}", (midi_f - midi_r) * 100.0


def main() -> None:
    x = [1.0, 0.0, -1.0, 0.0]
    print("[Tahap 1] Contoh Numerik DFT (N=4):")
    for k, val in enumerate(fft_lib.dft(x)):
        print(f"  X[{k}] = {val.real:+.3f} {val.imag:+.3f}j | |X[{k}]|={abs(val):.3f}")

    rng = np.random.default_rng(7)
    x_rand = rng.normal(size=64)
    diff = float(np.max(np.abs(np.array(fft_lib.dft(x_rand)) - np.array(fft_lib.fft(x_rand)))))
    print(f"\n[Tahap 2] Verifikasi DFT vs Cooley-Tukey FFT (N=64) | Max diff = {diff:.3e}")

    fs = 4096
    print("\n[Tahap 3] Deteksi Nada pada Harmonik & Vibrato:")
    cases = {
        "A4_stabil": generate_tone(440.0, fs, 0.5, harmonics={1: 1.0, 2: 0.3}),
        "A4_harmonic_heavy": generate_tone(440.0, fs, 0.5, harmonics={1: 0.3, 2: 1.0, 3: 0.8}),
        "A4_vibrato": generate_tone(440.0, fs, 0.5, harmonics={1: 1.0, 2: 0.4}, vibrato_hz=5.5, vibrato_depth_hz=6.0),
    }
    for name, sig in cases.items():
        f_est = fft_lib.detect_pitch_fft(sig, fs, frame_sec=0.5)
        note, cents = freq_to_note(f_est)
        print(f"  {name:18s} -> f_est={f_est:6.2f} Hz | note={note:4s} | err={cents:+6.1f} cents")

    sig_leak = generate_tone(440.0, fs, 0.25, harmonics={1: 1.0, 2: 0.4})
    freqs, mag_rect = fft_lib.compute_spectrum(sig_leak, fs, frame_sec=0.25, window_type="none", n_fft=1024)
    _, mag_hamm = fft_lib.compute_spectrum(sig_leak, fs, frame_sec=0.25, window_type="hamming", n_fft=1024)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(freqs, 20.0 * np.log10(mag_rect + 1e-9), label="Tanpa Window (Rectangular)", alpha=0.8)
    ax.plot(freqs, 20.0 * np.log10(mag_hamm + 1e-9), label="Hamming Window", linewidth=1.6)
    ax.set_xlim(0, 1500)
    ax.set_title("Efek Windowing terhadap Kebocoran Spektral (f0=440 Hz)", fontweight="bold")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Magnitudo (dB)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fast Fourier Transform) Efek Windowing Kebocoran Spektral.png", dpi=160)
    plt.close(fig)
    print(f"\nVisualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
