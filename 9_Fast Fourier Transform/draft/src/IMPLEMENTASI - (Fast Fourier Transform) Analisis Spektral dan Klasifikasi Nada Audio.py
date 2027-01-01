import importlib
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

fft_lib = importlib.import_module("LIBRARY - (Fast Fourier Transform) Math Library")
warnings.filterwarnings("ignore")

SAMPLE_RATE = 44100
DURATION = 1.0
RANDOM_SEED = 42

NOTE_FREQUENCIES: Dict[str, Dict[str, float]] = {
    "C": {"C3": 130.81, "C4": 261.63, "C5": 523.25},
    "D": {"D3": 146.83, "D4": 293.66, "D5": 587.33},
    "E": {"E3": 164.81, "E4": 329.63, "E5": 659.25},
    "F": {"F3": 174.61, "F4": 349.23, "F5": 698.46},
    "G": {"G3": 196.00, "G4": 392.00, "G5": 783.99},
    "A": {"A3": 220.00, "A4": 440.00, "A5": 880.00},
    "B": {"B3": 246.94, "B4": 493.88, "B5": 987.77},
}
VIBRATO_DEVIATION = {3: (1.5, 2.5), 4: (2.0, 2.5), 5: (3.0, 4.0)}


def generate_tone_signal(freq: float, category: str, vibrato_dev: float = 0.0, vibrato_rate: float = 5.5,
                         noise_level: float = 0.02, rng: np.random.Generator = None) -> np.ndarray:
    rng = rng or np.random.default_rng(RANDOM_SEED)
    t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION), endpoint=False)
    if category == "Stabil":
        phase = 2.0 * np.pi * freq * t
    else:
        phase = 2.0 * np.pi * freq * t + (vibrato_dev / vibrato_rate) * np.sin(2.0 * np.pi * vibrato_rate * t)
    sig = np.sin(phase) + 0.15 * np.sin(2.0 * phase) + 0.05 * np.sin(3.0 * phase)
    if noise_level > 0:
        sig += rng.normal(0, noise_level, size=t.shape)
    return sig.astype(np.float64)


def build_dataset() -> Tuple[List[np.ndarray], pd.DataFrame]:
    rng = np.random.default_rng(RANDOM_SEED)
    all_notes = [(note, int(lbl[-1]), lbl, freq) for note, octs in NOTE_FREQUENCIES.items() for lbl, freq in octs.items()]
    signals, records = [], []

    for i in range(150):
        note, oct_num, lbl, freq = all_notes[i % len(all_notes)]
        signals.append(generate_tone_signal(freq, "Stabil", noise_level=rng.uniform(0.01, 0.05), rng=rng))
        records.append({"note": note, "label": lbl, "target_freq": freq, "category": "Stabil"})

    for i in range(60):
        note, oct_num, lbl, freq = all_notes[i % len(all_notes)]
        low_d, high_d = VIBRATO_DEVIATION[oct_num]
        signals.append(generate_tone_signal(freq, "Vibrasi", vibrato_dev=float(rng.uniform(low_d, high_d)),
                                            vibrato_rate=float(rng.uniform(4.5, 6.5)),
                                            noise_level=rng.uniform(0.02, 0.08), rng=rng))
        records.append({"note": note, "label": lbl, "target_freq": freq, "category": "Vibrasi"})

    return signals, pd.DataFrame(records)


def match_note_by_frequency(detected_freq: float) -> str:
    all_refs = [(note, f) for note, octs in NOTE_FREQUENCIES.items() for f in octs.values()]
    return min(all_refs, key=lambda pair: abs(detected_freq - pair[1]))[0]


def save_individual_plots(sig_stabil: np.ndarray, sig_vibrasi: np.ndarray, y_test: np.ndarray,
                          y_pred: np.ndarray, class_names: List[str]) -> None:
    for sig, title, color, fname in [
        (sig_stabil, "Spektrum FFT - Nada Stabil (C4 ~ 261.63 Hz)", "#1f77b4", "Spektrum FFT Nada Stabil C4.png"),
        (sig_vibrasi, "Spektrum FFT - Nada Vibrasi (C4 ~ 261.63 Hz)", "#d62728", "Spektrum FFT Nada Vibrasi C4.png"),
    ]:
        freqs, mags = fft_lib.compute_spectrum(sig, SAMPLE_RATE, frame_sec=0.5, window_type="hamming")
        mask = freqs <= 1200
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.plot(freqs[mask], mags[mask], color=color, linewidth=1.3)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Frekuensi (Hz)")
        ax.set_ylabel("Magnitudo")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(VIS_DIR / f"VISUALISASI - (Fast Fourier Transform) {fname}", dpi=160)
        plt.close(fig)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)), yticks=np.arange(len(class_names)),
        xticklabels=class_names, yticklabels=class_names,
        title="Confusion Matrix - Klasifikasi Nada (MLP)", ylabel="Label Aktual", xlabel="Label Prediksi",
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Fast Fourier Transform) Confusion Matrix Klasifikasi Nada.png", dpi=160)
    plt.close(fig)


def main() -> None:
    print("ANALISIS SPEKTRAL DAN KLASIFIKASI NADA AUDIO (CUSTOM FFT)")
    signals, meta_df = build_dataset()
    feat_df = pd.DataFrame([fft_lib.extract_spectral_summary(sig, SAMPLE_RATE, frame_sec=0.5) for sig in signals])
    full_df = pd.concat([meta_df, feat_df], axis=1)

    freq_match_preds = full_df["fundamental_freq"].apply(match_note_by_frequency)
    print(f"Akurasi Frequency-Matching: {accuracy_score(full_df['note'], freq_match_preds) * 100:.2f}%")

    feature_cols = ["fundamental_freq", "dominant_amp", "spectral_centroid", "spectral_bandwidth"]
    X = full_df[feature_cols].values
    le = LabelEncoder()
    y = le.fit_transform(full_df["note"].values)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y)
    scaler = StandardScaler()
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", max_iter=500, random_state=RANDOM_SEED)
    mlp.fit(scaler.fit_transform(X_train), y_train)
    y_pred = mlp.predict(scaler.transform(X_test))

    print(f"Akurasi MLP: {accuracy_score(y_test, y_pred) * 100:.2f}% | Precision: {precision_score(y_test, y_pred, average='macro', zero_division=0) * 100:.2f}% | Recall: {recall_score(y_test, y_pred, average='macro', zero_division=0) * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

    idx_s = int(full_df[(full_df["label"] == "C4") & (full_df["category"] == "Stabil")].index[0])
    idx_v = int(full_df[(full_df["label"] == "C4") & (full_df["category"] == "Vibrasi")].index[0])
    save_individual_plots(signals[idx_s], signals[idx_v], y_test, y_pred, list(le.classes_))
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
