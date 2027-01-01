from pathlib import Path
import numpy as np
from scipy.io import wavfile


def record_vowel_wav(output_path: Path, duration_sec: float = 5.0, sample_rate: int = 16000) -> Path:
    """Merekam suara vokal asli dari mikrofon (memerlukan `sounddevice`)."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Install `sounddevice` untuk merekam mic langsung, atau letakkan file .wav di data/raw_vowels/.") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Rekam '{output_path.stem}' selama {duration_sec} detik...")
    audio = sd.rec(int(duration_sec * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    mono = np.squeeze(audio)
    peak = np.max(np.abs(mono)) + 1e-12
    pcm16 = np.int16(np.clip(mono / peak, -1.0, 1.0) * 32767)
    wavfile.write(str(output_path), sample_rate, pcm16)
    return output_path


def load_wav_mono(path: Path, target_sr: int | None = None) -> tuple[int, np.ndarray]:
    """Memuat file WAV asli dan mengonversinya ke sinyal mono float64 ternormalisasi puncak."""
    sr, data = wavfile.read(str(path))
    if data.ndim > 1:
        data = data.mean(axis=1)
    signal = data.astype(np.float64)
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = signal / max_val

    if target_sr is not None and target_sr != sr:
        duration = len(signal) / sr
        new_len = int(round(duration * target_sr))
        old_idx = np.linspace(0.0, 1.0, num=len(signal), endpoint=False)
        new_idx = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        signal = np.interp(new_idx, old_idx, signal)
        sr = target_sr

    return sr, signal


def trim_voiced_segment(signal: np.ndarray, sr: int, frame_ms: float = 25.0, energy_ratio: float = 0.15) -> np.ndarray:
    """Voice Activity Detection sederhana berbasis energi RMS untuk memotong hening awal/akhir."""
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    n_frames = len(signal) // frame_len
    if n_frames == 0:
        return signal
    frames = signal[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    threshold = energy_ratio * np.max(rms)
    active = np.where(rms >= threshold)[0]
    if len(active) == 0:
        return signal
    start = max(0, (active[0] - 1) * frame_len)
    end = min(len(signal), (active[-1] + 2) * frame_len)
    return signal[start:end]


def load_vowel_dataset(data_dir: Path, target_sr: int = 16000) -> dict[str, tuple[int, np.ndarray]]:
    """Memuat semua file <vokal>.wav (misal a.wav, i.wav, u.wav, e.wav, o.wav)."""
    dataset: dict[str, tuple[int, np.ndarray]] = {}
    for wav_path in sorted(data_dir.glob("*.wav")):
        label = wav_path.stem.split("_")[0].lower()
        sr, sig = load_wav_mono(wav_path, target_sr=target_sr)
        dataset[wav_path.stem] = (sr, sig)
    return dataset