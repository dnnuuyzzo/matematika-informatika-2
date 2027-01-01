import importlib
import json
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

fft_lib = importlib.import_module("LIBRARY - (Fast Fourier Transform) Math Library")


@dataclass
class AudioSample:
    signal: np.ndarray
    sample_rate: int
    midi_true: int
    freq_true: float
    regime: str


def midi_to_freq(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def freq_to_midi(freq: float) -> float:
    return 69.0 + 12.0 * np.log2(max(freq, 1e-6) / 440.0)


def generate_benchmark_dataset(seed: int = 42, sample_rate: int = 44100, duration: float = 0.5, samples_per_regime: int = 16) -> list[AudioSample]:
    rng = np.random.default_rng(seed)
    t = np.arange(int(sample_rate * duration), dtype=np.float64) / sample_rate
    midis = np.arange(48, 84)
    regimes = ["stable", "vibrato", "harmonic_heavy", "noisy", "inharmonic"]
    dataset: list[AudioSample] = []

    for regime in regimes:
        for _ in range(samples_per_regime):
            midi = int(rng.choice(midis))
            f0 = midi_to_freq(midi)
            detune = rng.uniform(-12.0, 12.0) if regime != "stable" else rng.uniform(-2.0, 2.0)
            f_eff = f0 * (2.0 ** (detune / 1200.0))

            if regime == "vibrato":
                rate, depth = rng.uniform(4.5, 6.5), max(1.5, 0.015 * f_eff)
                phase = 2.0 * np.pi * f_eff * t + (depth / rate) * np.sin(2.0 * np.pi * rate * t)
                harmonics = [1.0, 0.45, 0.2]
            elif regime == "harmonic_heavy":
                phase = 2.0 * np.pi * f_eff * t
                harmonics = [0.35, 1.0, 0.85, 0.5]
            elif regime == "inharmonic":
                phase = 2.0 * np.pi * f_eff * t
                harmonics = [0.8, 0.4, 0.25]
            else:
                phase = 2.0 * np.pi * f_eff * t
                harmonics = [1.0, 0.35, 0.15]

            sig = np.zeros_like(t)
            for h_idx, amp in enumerate(harmonics, start=1):
                stretch = (1.0 + 0.003 * (h_idx**2)) if regime == "inharmonic" else float(h_idx)
                sig += amp * np.sin(stretch * phase)
            if regime == "inharmonic":
                sig += 0.35 * np.sin(2.0 * np.pi * (f_eff * 1.498) * t)

            sig *= np.minimum(1.0, t / 0.03) * np.exp(-0.6 * t)
            snr_db = rng.uniform(5.0, 12.0) if regime == "noisy" else rng.uniform(22.0, 35.0)
            noise_pwr = (np.mean(sig**2) + 1e-12) / (10.0 ** (snr_db / 10.0))
            sig = sig + rng.normal(0.0, np.sqrt(noise_pwr), size=sig.shape)
            sig /= np.max(np.abs(sig)) + 1e-12
            dataset.append(AudioSample(sig, sample_rate, midi, f0, regime))
    return dataset


def evaluate_detector(detector_fn, samples: list[AudioSample]) -> dict[str, float]:
    exact_hits = chroma_hits = 0
    cents_errs, latencies = [], []
    for s in samples:
        t0 = time.perf_counter()
        f_est = detector_fn(s.signal, s.sample_rate)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        midi_est = freq_to_midi(f_est)
        err = abs(midi_est - s.midi_true) * 100.0
        cents_errs.append(err)
        if err <= 50.0:
            exact_hits += 1
        cdiff = min(abs((round(midi_est) - s.midi_true) % 12), 12 - abs((round(midi_est) - s.midi_true) % 12))
        if cdiff == 0:
            chroma_hits += 1
    n = len(samples)
    return {"note_acc": exact_hits / n, "chroma_acc": chroma_hits / n, "median_cents_err": float(np.median(cents_errs)), "latency_ms": float(np.mean(latencies))}


def run_experiments(samples: list[AudioSample]) -> dict:
    # Exp 1: Windowing & zero-padding
    exp1 = []
    base_n = 1 << int(np.ceil(np.log2(int(44100 * 0.25))))
    for win in ["none", "hamming", "hann", "blackmanharris"]:
        for pad in [1, 2, 4]:
            fn = partial(fft_lib.detect_pitch_fft, frame_sec=0.25, window_type=win, n_fft=base_n * pad)
            exp1.append({"window": win, "pad_mult": pad, **evaluate_detector(fn, samples)})

    # Exp 2: Algorithm comparison per regime
    algos = {
        "FFT_Argmax": partial(fft_lib.detect_pitch_fft, window_type="hamming"),
        "FFT_Parabolic": partial(fft_lib.detect_pitch_parabolic, window_type="hann"),
        "HPS_4x": partial(fft_lib.detect_pitch_hps, harmonics=4, window_type="hann"),
        "Autocorr": fft_lib.detect_autocorrelation,
    }
    exp2 = []
    for reg in sorted({s.regime for s in samples}):
        sub = [s for s in samples if s.regime == reg]
        for name, fn in algos.items():
            exp2.append({"regime": reg, "algorithm": name, **evaluate_detector(fn, sub)})

    # Exp 3: Frame duration trade-off
    exp3 = []
    for fsec in [0.05, 0.10, 0.25, 0.50]:
        for name, fn_base in [("FFT_Argmax", fft_lib.detect_pitch_fft), ("HPS_4x", fft_lib.detect_pitch_hps)]:
            exp3.append({"frame_sec": fsec, "algorithm": name, **evaluate_detector(partial(fn_base, frame_sec=fsec), samples)})

    # Exp 4: Ablation pipeline
    configs = [
        ("Raw_Argmax", partial(fft_lib.detect_pitch_fft, frame_sec=0.25, window_type="none")),
        ("+Hamming", partial(fft_lib.detect_pitch_fft, frame_sec=0.25, window_type="hamming")),
        ("+Parabolic", partial(fft_lib.detect_pitch_parabolic, frame_sec=0.25, window_type="hann")),
        ("+HPS_3x", partial(fft_lib.detect_pitch_hps, harmonics=3, frame_sec=0.25, window_type="hann")),
        ("+HPS_5x", partial(fft_lib.detect_pitch_hps, harmonics=5, frame_sec=0.25, window_type="hann")),
    ]
    exp4 = [{"stage": st, **evaluate_detector(fn, samples)} for st, fn in configs]
    return {"exp1": exp1, "exp2": exp2, "exp3": exp3, "exp4": exp4}


def save_plots(res: dict) -> None:
    # Plot 1: Heatmap
    rows1 = res["exp1"]
    wins = sorted({r["window"] for r in rows1})
    pads = sorted({r["pad_mult"] for r in rows1})
    grid = np.array([[next(r["note_acc"] for r in rows1 if r["window"] == w and r["pad_mult"] == p) for p in pads] for w in wins])
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    im = ax.imshow(grid, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(pads)), [f"{p}x" for p in pads])
    ax.set_yticks(range(len(wins)), wins)
    for i in range(len(wins)):
        for j in range(len(pads)):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color="white", fontsize=9)
    fig.colorbar(im, ax=ax, label="Note Accuracy")
    ax.set_title("Akurasi Nada: Window Function vs Zero-Padding", fontweight="bold")
    ax.set_xlabel("Zero-Padding Multiplier")
    ax.set_ylabel("Window Function")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fast Fourier Transform) Heatmap Windowing vs Zero Padding.png", dpi=160)
    plt.close(fig)

    # Plot 2: Regimes
    rows2 = res["exp2"]
    regs, algos = sorted({r["regime"] for r in rows2}), sorted({r["algorithm"] for r in rows2})
    x = np.arange(len(regs))
    w = 0.8 / len(algos)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for k, alg in enumerate(algos):
        vals = [next(r["note_acc"] for r in rows2 if r["regime"] == reg and r["algorithm"] == alg) for reg in regs]
        ax.bar(x + k * w, vals, width=w, label=alg)
    ax.set_xticks(x + w * (len(algos) - 1) / 2, regs)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Note Accuracy (±50 cents)")
    ax.set_title("Perbandingan Algoritma Deteksi Pitch per Karakteristik Sinyal", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fast Fourier Transform) Perbandingan Algoritma per Regime.png", dpi=160)
    plt.close(fig)

    # Plot 3: Frame trade-off
    rows3 = res["exp3"]
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for alg in sorted({r["algorithm"] for r in rows3}):
        sub = sorted([r for r in rows3 if r["algorithm"] == alg], key=lambda d: d["frame_sec"])
        ax.plot([r["frame_sec"] for r in sub], [r["note_acc"] for r in sub], marker="o", linewidth=2, label=alg)
    ax.set_xscale("log")
    ax.set_xlabel("Durasi Frame (detik, skala log)")
    ax.set_ylabel("Note Accuracy")
    ax.set_title("Trade-off Durasi Frame terhadap Akurasi Deteksi Pitch", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fast Fourier Transform) Tradeoff Durasi Frame.png", dpi=160)
    plt.close(fig)

    # Plot 4: Ablation
    rows4 = res["exp4"]
    x4 = np.arange(len(rows4))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(x4, [r["note_acc"] for r in rows4], marker="o", linewidth=2, label="Exact Note Acc")
    ax.plot(x4, [r["chroma_acc"] for r in rows4], marker="s", linestyle="--", linewidth=2, label="Chroma Acc")
    ax.set_xticks(x4, [r["stage"] for r in rows4], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Studi Ablasi Pipeline Deteksi Nada", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fast Fourier Transform) Ablasi Pipeline Deteksi Nada.png", dpi=160)
    plt.close(fig)


def main() -> None:
    print("EKSPERIMEN KOMPARATIF DETEKSI PITCH (CUSTOM FFT)")
    samples = generate_benchmark_dataset()
    res = run_experiments(samples)
    save_plots(res)
    report_path = OUT_DIR / "LAPORAN - (Fast Fourier Transform) Hasil Evaluasi Deteksi Pitch.json"
    report_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Laporan tersimpan di: {report_path}")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
