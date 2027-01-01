"""
Unit Test untuk Library Matematis Deret Fourier (Python unittest).

Menguji seluruh komponen inti pada `LIBRARY - (Fourier Series) Math Library.py`:
1. Ortogonalitas basis sinus-kosinus terhadap matriks identitas.
2. Akurasi koefisien numerik gelombang gigi gergaji vs eksak b_k = 2A / (k*pi).
3. Akurasi koefisien numerik gelombang kotak vs eksak b_k = 4A / ((2m-1)*pi).
4. Akurasi koefisien numerik gelombang segitiga vs eksak a_k = 8A / (pi^2 * k^2).
5. Konvergensi dan konsistensi Teorema Parseval.
6. Kesetaraan bentuk trigonometri, amplitudo-fase, dan eksponensial kompleks.
7. Peredaman fenomena Gibbs menggunakan faktor sigma Lanczos.
8. Validasi input terhadap parameter tak valid.
"""

from __future__ import annotations

import importlib
import math
import sys
import unittest
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

fs = importlib.import_module("LIBRARY - (Fourier Series) Math Library")


class TestFourierSeriesMathLibrary(unittest.TestCase):
    """Kumpulan pengujian unit untuk memverifikasi ketepatan matematis Deret Fourier."""

    def test_orthogonality_basis_identity(self) -> None:
        """Memverifikasi matriks hasil kali dalam basis Fourier membentuk matriks identitas."""
        labels, matrix = fs.check_orthogonality_matrix(period=2.0, max_order=3, n_subintervals=800)
        size = len(labels)
        self.assertEqual(size, 7)
        for i in range(size):
            for j in range(size):
                expected = 1.0 if i == j else 0.0
                self.assertAlmostEqual(matrix[i][j], expected, places=9)

    def test_sawtooth_coefficients_vs_exact(self) -> None:
        """Membandingkan koefisien numerik Simpson gelombang gigi gergaji terhadap 2A/(k*pi)."""
        A = 2.5
        T = 0.0002
        N = 8
        num = fs.compute_fourier_coefficients(
            lambda t: fs.sawtooth_wave(t, amplitude=A, period=T),
            period=T,
            n_harmonics=N,
            n_subintervals=2000,
            method="simpson",
        )
        exact = fs.sawtooth_exact_coefficients(N, amplitude=A)

        self.assertAlmostEqual(num["a0"], exact["a0"], places=8)
        for k_idx in range(N):
            self.assertAlmostEqual(num["ak"][k_idx], exact["ak"][k_idx], places=8)
            self.assertAlmostEqual(num["bk"][k_idx], exact["bk"][k_idx], places=8)

    def test_square_wave_coefficients_vs_exact(self) -> None:
        """Membandingkan koefisien numerik gelombang kotak terhadap 4A/((2m-1)*pi)."""
        A = 1.5
        T = 1.0
        N = 9
        num = fs.compute_fourier_coefficients(
            lambda t: fs.square_wave(t, amplitude=A, period=T),
            period=T,
            n_harmonics=N,
            n_subintervals=2000,
            method="simpson",
        )
        exact = fs.square_exact_coefficients(N, amplitude=A)

        self.assertAlmostEqual(num["a0"], 0.0, places=9)
        for k_idx in range(N):
            self.assertAlmostEqual(num["ak"][k_idx], exact["ak"][k_idx], places=9)
            self.assertAlmostEqual(num["bk"][k_idx], exact["bk"][k_idx], places=7)

    def test_triangle_wave_coefficients_vs_exact(self) -> None:
        """Membandingkan koefisien numerik gelombang segitiga terhadap 8A/(pi^2*k^2)."""
        A = 2.0
        T = 4.0
        N = 7
        num = fs.compute_fourier_coefficients(
            lambda t: fs.triangle_wave(t, amplitude=A, period=T),
            period=T,
            n_harmonics=N,
            n_subintervals=2000,
            method="simpson",
        )
        exact = fs.triangle_exact_coefficients(N, amplitude=A)

        self.assertAlmostEqual(num["a0"], 0.0, places=9)
        for k_idx in range(N):
            self.assertAlmostEqual(num["ak"][k_idx], exact["ak"][k_idx], places=8)
            self.assertAlmostEqual(num["bk"][k_idx], exact["bk"][k_idx], places=9)

    def test_parseval_convergence_and_exact_polynomial(self) -> None:
        """Menguji konvergensi Parseval pada gigi gergaji dan kesamaan eksak pada sinyal polinomial trigonometri."""
        T = 2.0 * math.pi
        # 1) Polinomial trigonometri murni: f(t) = 1.5 + 2*cos(t) - 3*sin(2t)
        poly = lambda t: 1.5 + 2.0 * math.cos(t) - 3.0 * math.sin(2.0 * t)
        c_poly = fs.compute_fourier_coefficients(poly, period=T, n_harmonics=4, n_subintervals=1000)
        p_poly = fs.verify_parseval(poly, T, c_poly["a0"], c_poly["ak"], c_poly["bk"], n_subintervals=1000)
        expected_power = 1.5**2 + 0.5 * (2.0**2 + (-3.0) ** 2)
        self.assertAlmostEqual(p_poly["time_power"], expected_power, places=9)
        self.assertAlmostEqual(p_poly["freq_power"], expected_power, places=9)
        self.assertLess(p_poly["abs_diff"], 1e-9)

        # 2) Konvergensi monoton Parseval pada gelombang gigi gergaji
        saw = lambda t: fs.sawtooth_wave(t, amplitude=1.0, period=1.0)
        ratios = []
        for n in (2, 8, 30):
            c = fs.compute_fourier_coefficients(saw, period=1.0, n_harmonics=n, n_subintervals=2000)
            pv = fs.verify_parseval(saw, 1.0, c["a0"], c["ak"], c["bk"], n_subintervals=2000)
            ratios.append(pv["energy_ratio"])
        self.assertTrue(ratios[0] < ratios[1] < ratios[2] <= 1.0001)
        self.assertGreater(ratios[2], 0.97)

    def test_trigonometric_amplitude_phase_and_complex_equivalence(self) -> None:
        """Memverifikasi kesetaraan rekonstruksi bentuk trigonometri, amplitudo-fase, dan eksponensial kompleks."""
        T = 1.5
        omega0 = 2.0 * math.pi / T
        signal = lambda t: 0.7 + 1.2 * math.cos(omega0 * t) - 0.8 * math.sin(omega0 * t) + 0.5 * math.sin(3.0 * omega0 * t)

        trig = fs.compute_fourier_coefficients(signal, period=T, n_harmonics=5, n_subintervals=1000)
        amps, phases = fs.compute_amplitude_phase(trig["ak"], trig["bk"])
        comp = fs.compute_complex_coefficients(signal, period=T, n_harmonics=5, n_subintervals=1000)

        # Uji relasi C_k = (a_k - i*b_k)/2 dan C_-k = (a_k + i*b_k)/2
        self.assertAlmostEqual(comp[0].real, 0.5 * trig["a0"], places=9)
        self.assertAlmostEqual(comp[0].imag, 0.0, places=9)
        for k in range(1, 6):
            expected_pos = complex(0.5 * trig["ak"][k - 1], -0.5 * trig["bk"][k - 1])
            expected_neg = complex(0.5 * trig["ak"][k - 1], 0.5 * trig["bk"][k - 1])
            self.assertAlmostEqual(comp[k].real, expected_pos.real, places=9)
            self.assertAlmostEqual(comp[k].imag, expected_pos.imag, places=9)
            self.assertAlmostEqual(comp[-k].real, expected_neg.real, places=9)
            self.assertAlmostEqual(comp[-k].imag, expected_neg.imag, places=9)

        # Uji kesamaan titik evaluasi sinyal pada beberapa waktu uji
        test_ts = [0.0, 0.23, 0.61, 1.12, 1.44]
        y_trig = fs.evaluate_fourier_series(test_ts, trig["a0"], trig["ak"], trig["bk"], T)
        y_comp = fs.evaluate_complex_fourier_series(test_ts, comp, T)
        for t_val, yt, yc in zip(test_ts, y_trig, y_comp):
            y_amp_phase = 0.5 * trig["a0"] + sum(
                amps[idx] * math.cos((idx + 1) * omega0 * t_val + phases[idx])
                for idx in range(len(amps))
            )
            self.assertAlmostEqual(yt, signal(t_val), places=9)
            self.assertAlmostEqual(yt, y_amp_phase, places=9)
            self.assertAlmostEqual(yt, yc.real, places=9)
            self.assertAlmostEqual(yc.imag, 0.0, places=9)

    def test_lanczos_damping_and_error_metrics(self) -> None:
        """Menguji reduksi overshoot Gibbs oleh faktor Lanczos dan konsistensi metrik ISE/MSE/RMSE."""
        T = 1.0
        exact = fs.square_exact_coefficients(51, amplitude=1.0)
        ts = [0.001 + i * 0.0005 for i in range(400)]
        raw_vals = fs.evaluate_fourier_series(ts, exact["a0"], exact["ak"], exact["bk"], T, use_lanczos=False)
        damped_vals = fs.evaluate_fourier_series(ts, exact["a0"], exact["ak"], exact["bk"], T, use_lanczos=True)

        raw_peak = max(raw_vals)
        damped_peak = max(damped_vals)
        # Fenomena Gibbs klasik: overshoot sekitar 1.179 (8.95% dari tinggi lompatan 2A)
        self.assertGreater(raw_peak, 1.15)
        self.assertLess(damped_peak, 1.03)

        metrics = fs.compute_error_metrics(
            lambda t: fs.sawtooth_wave(t, amplitude=1.0, period=T),
            period=T,
            a0=0.0,
            ak=[0.0] * 4,
            bk=fs.sawtooth_exact_coefficients(4, amplitude=1.0)["bk"],
            n_subintervals=2000,
        )
        # Energi analitik gigi gergaji A=1 pada [0,1] adalah 1/3; galat kuadrat teoritis = 1/3 - 0.5*sum(b_k^2)
        expected_ise = (1.0 / 3.0) - 0.5 * sum(b * b for b in fs.sawtooth_exact_coefficients(4, 1.0)["bk"])
        self.assertAlmostEqual(metrics["ise"], expected_ise, places=6)
        self.assertAlmostEqual(metrics["rmse"], math.sqrt(metrics["mse"]), places=12)
        self.assertGreater(metrics["snr_db"], 8.0)

    def test_input_validation(self) -> None:
        """Memastikan parameter tak valid ditolak dengan ValueError."""
        with self.assertRaises(ValueError):
            fs.compute_fourier_coefficients(math.sin, period=-1.0, n_harmonics=3)
        with self.assertRaises(ValueError):
            fs.compute_fourier_coefficients(math.sin, period=1.0, n_harmonics=-2)
        with self.assertRaises(ValueError):
            fs.integrate_simpson(math.sin, 0.0, 1.0, n_subintervals=101)
        with self.assertRaises(ValueError):
            fs.compute_fourier_coefficients(math.sin, period=1.0, n_harmonics=2, method="unknown")
        with self.assertRaises(ValueError):
            fs.compute_amplitude_phase([1.0, 2.0], [1.0])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestFourierSeriesMathLibrary)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    print("[PASS] Seluruh unit test Python untuk Fourier Series Math Library berhasil.")
