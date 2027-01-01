import importlib
import math
import sys
from pathlib import Path

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

fft_lib = importlib.import_module("LIBRARY - (Fast Fourier Transform) Math Library")


def run_tests() -> None:
    x = np.array([1.0, 0.0, -1.0, 0.0, 2.0, -0.5, 0.25, 1.5])
    res_dft = np.array(fft_lib.dft(x))
    res_fft = np.array(fft_lib.fft(x))
    res_fast = fft_lib.fft_fast(x)

    assert np.max(np.abs(res_dft - res_fft)) < 1e-9
    assert np.max(np.abs(res_dft - res_fast)) < 1e-9

    fs = 44100
    t = np.linspace(0, 0.5, fs // 2, endpoint=False)
    sig = np.sin(2.0 * math.pi * 440.0 * t) + 0.4 * np.sin(2.0 * math.pi * 880.0 * t)
    sig4 = sig + 0.3 * np.sin(2.0 * math.pi * 1320.0 * t) + 0.2 * np.sin(2.0 * math.pi * 1760.0 * t)
    assert abs(fft_lib.detect_pitch_fft(sig, fs) - 440.0) < 5.0
    assert abs(fft_lib.detect_pitch_parabolic(sig, fs) - 440.0) < 1.5
    assert abs(fft_lib.detect_pitch_hps(sig, fs, harmonics=2) - 440.0) < 5.0
    assert abs(fft_lib.detect_pitch_hps(sig4, fs, harmonics=4) - 440.0) < 5.0
    assert abs(fft_lib.detect_autocorrelation(sig, fs) - 440.0) < 5.0
    print("[PASS] Seluruh pengujian Fast Fourier Transform Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
