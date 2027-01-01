/**
 * Library Matematis Mandiri: Deret Fourier (Fourier Series) — Java.
 *
 * Menyediakan implementasi mandiri dari nol untuk integrasi numerik komposit
 * (Trapesium dan Simpson 1/3), koefisien Deret Fourier trigonometri, bentuk
 * amplitudo-fase, koefisien eksponensial kompleks, faktor sigma Lanczos,
 * gelombang periodik kanonik, verifikasi Teorema Parseval, dan metrik galat L^2.
 *
 * RUMUS MATEMATIS:
 * 1. omega_0 = 2 * pi / T
 * 2. f(t) ~= a_0 / 2 + sum_{k=1}^{N} [a_k * cos(k * omega_0 * t) + b_k * sin(k * omega_0 * t)]
 * 3. a_0 = (2 / T) * integral_0^T f(t) dt
 *    a_k = (2 / T) * integral_0^T f(t) * cos(k * omega_0 * t) dt
 *    b_k = (2 / T) * integral_0^T f(t) * sin(k * omega_0 * t) dt
 * 4. c_k = sqrt(a_k^2 + b_k^2), phi_k = atan2(-b_k, a_k)
 * 5. C_k = (1 / T) * integral_0^T f(t) * exp(-i * k * omega_0 * t) dt
 * 6. sigma_k = sin(pi * k / (N + 1)) / (pi * k / (N + 1))
 * 7. Parseval: (1 / T) * integral_0^T |f(t)|^2 dt = (a_0 / 2)^2 + (1 / 2) * sum (a_k^2 + b_k^2)
 */

import java.util.Locale;
import java.util.function.DoubleUnaryOperator;

public class FourierSeriesMathLibrary {

    /**
     * Representasi bilangan kompleks sederhana (real + i * imag).
     */
    public static class Complex {
        public final double re;
        public final double im;

        /** Konstruktor bilangan kompleks. */
        public Complex(double re, double im) {
            this.re = re;
            this.im = im;
        }

        /** Modulus |z| = sqrt(re^2 + im^2). */
        public double abs() {
            return Math.hypot(re, im);
        }
    }

    /**
     * Wadah hasil perhitungan koefisien Deret Fourier trigonometri.
     */
    public static class FourierCoefficients {
        public final double period;
        public final double omega0;
        public final double a0;
        public final double[] ak;
        public final double[] bk;

        /** Konstruktor koefisien Deret Fourier. */
        public FourierCoefficients(double period, double a0, double[] ak, double[] bk) {
            this.period = period;
            this.omega0 = (2.0 * Math.PI) / period;
            this.a0 = a0;
            this.ak = ak;
            this.bk = bk;
        }
    }

    /**
     * Wadah hasil verifikasi Teorema Parseval.
     */
    public static class ParsevalResult {
        public final double timePower;
        public final double freqPower;
        public final double absDiff;
        public final double energyRatio;

        /** Konstruktor hasil Parseval. */
        public ParsevalResult(double timePower, double freqPower) {
            this.timePower = timePower;
            this.freqPower = freqPower;
            this.absDiff = Math.abs(timePower - freqPower);
            this.energyRatio = timePower > 0.0 ? freqPower / timePower : 1.0;
        }
    }

    /**
     * Wadah metrik galat aproksimasi L^2 (ISE, MSE, RMSE, SNR dB).
     */
    public static class ErrorMetrics {
        public final double ise;
        public final double mse;
        public final double rmse;
        public final double snrDb;

        /** Konstruktor metrik galat. */
        public ErrorMetrics(double ise, double mse, double rmse, double snrDb) {
            this.ise = ise;
            this.mse = mse;
            this.rmse = rmse;
            this.snrDb = snrDb;
        }
    }

    /** Validasi bilangan positif berhingga. */
    private static void validatePositive(double value, String name) {
        if (!Double.isFinite(value) || value <= 0.0) {
            throw new IllegalArgumentException("Parameter '" + name + "' harus positif berhingga.");
        }
    }

    /** Modulo positif dalam rentang [0, period). */
    private static double positiveMod(double x, double period) {
        double r = x % period;
        return r < 0.0 ? r + period : r;
    }

    /**
     * Integrasi numerik real dengan Aturan Trapesium Komposit.
     *
     * RUMUS MATEMATIS:
     *   integral_a^b g(t) dt ~= h * [0.5 * (g(t_0) + g(t_M)) + sum_{j=1}^{M-1} g(t_j)]
     */
    public static double integrateTrapezoid(
            DoubleUnaryOperator func, double a, double b, int nSubintervals, double endpointEps) {
        if (nSubintervals < 2) {
            throw new IllegalArgumentException("nSubintervals harus >= 2.");
        }
        if (a == b) return 0.0;
        double h = (b - a) / nSubintervals;
        double eps = endpointEps * Math.abs(h);
        double tStart = b > a ? a + eps : a - eps;
        double tEnd = b > a ? b - eps : b + eps;

        double total = 0.5 * (func.applyAsDouble(tStart) + func.applyAsDouble(tEnd));
        for (int j = 1; j < nSubintervals; j++) {
            total += func.applyAsDouble(a + j * h);
        }
        return total * h;
    }

    /**
     * Integrasi numerik real dengan Aturan Simpson 1/3 Komposit (orde galat O(h^4)).
     *
     * RUMUS MATEMATIS:
     *   integral_a^b g(t) dt ~= (h / 3) * [g(t_0) + g(t_M) + 4*sum_{ganjil} g(t_j) + 2*sum_{genap} g(t_j)]
     */
    public static double integrateSimpson(
            DoubleUnaryOperator func, double a, double b, int nSubintervals, double endpointEps) {
        if (nSubintervals < 2 || nSubintervals % 2 != 0) {
            throw new IllegalArgumentException("Simpson 1/3 membutuhkan nSubintervals genap >= 2.");
        }
        if (a == b) return 0.0;
        double h = (b - a) / nSubintervals;
        double eps = endpointEps * Math.abs(h);
        double tStart = b > a ? a + eps : a - eps;
        double tEnd = b > a ? b - eps : b + eps;

        double endSum = func.applyAsDouble(tStart) + func.applyAsDouble(tEnd);
        double oddSum = 0.0;
        double evenSum = 0.0;
        for (int j = 1; j < nSubintervals; j++) {
            double val = func.applyAsDouble(a + j * h);
            if (j % 2 == 1) {
                oddSum += val;
            } else {
                evenSum += val;
            }
        }
        return (h / 3.0) * (endSum + 4.0 * oddSum + 2.0 * evenSum);
    }

    /** Gelombang gigi gergaji p(t) = A_0 + (2A/T) * (T/2 - (t mod T)). */
    public static double sawtoothWave(double t, double amplitude, double period, double offset) {
        validatePositive(period, "period");
        double u = positiveMod(t, period);
        return offset + (2.0 * amplitude / period) * (0.5 * period - u);
    }

    /** Gelombang kotak ganjil periodik berperiode T dengan titik tengah Dirichlet. */
    public static double squareWave(double t, double amplitude, double period, double offset) {
        validatePositive(period, "period");
        double u = positiveMod(t, period);
        double halfT = 0.5 * period;
        double tol = 1e-12 * period;
        if (u < tol || Math.abs(u - halfT) < tol || Math.abs(u - period) < tol) {
            return offset;
        }
        return offset + (u < halfT ? amplitude : -amplitude);
    }

    /** Gelombang segitiga genap kontinu periodik berperiode T. */
    public static double triangleWave(double t, double amplitude, double period, double offset) {
        validatePositive(period, "period");
        double u = positiveMod(t, period) / period;
        return offset + amplitude * (4.0 * Math.abs(u - 0.5) - 1.0);
    }

    /**
     * Menghitung koefisien Deret Fourier trigonometri (a_0, a_k, b_k) via Simpson 1/3.
     *
     * RUMUS MATEMATIS:
     *   a_0 = (2 / T) * integral_0^T f(t) dt
     *   a_k = (2 / T) * integral_0^T f(t) * cos(k * omega_0 * t) dt
     *   b_k = (2 / T) * integral_0^T f(t) * sin(k * omega_0 * t) dt
     */
    public static FourierCoefficients computeFourierCoefficients(
            DoubleUnaryOperator func, double period, int nHarmonics, int nSubintervals) {
        validatePositive(period, "period");
        if (nHarmonics < 0) {
            throw new IllegalArgumentException("nHarmonics harus >= 0.");
        }
        double omega0 = (2.0 * Math.PI) / period;
        double eps = 1e-9;

        double a0 = (2.0 / period) * integrateSimpson(func, 0.0, period, nSubintervals, eps);
        double[] ak = new double[nHarmonics];
        double[] bk = new double[nHarmonics];

        for (int k = 1; k <= nHarmonics; k++) {
            final double wk = k * omega0;
            ak[k - 1] = (2.0 / period)
                    * integrateSimpson(t -> func.applyAsDouble(t) * Math.cos(wk * t), 0.0, period, nSubintervals, eps);
            bk[k - 1] = (2.0 / period)
                    * integrateSimpson(t -> func.applyAsDouble(t) * Math.sin(wk * t), 0.0, period, nSubintervals, eps);
        }
        return new FourierCoefficients(period, a0, ak, bk);
    }

    /**
     * Menghitung koefisien eksponensial kompleks C_k untuk k = -N..N (disimpan di indeks k + N).
     *
     * RUMUS MATEMATIS:
     *   C_k = (1 / T) * integral_0^T f(t) * exp(-i * k * omega_0 * t) dt
     */
    public static Complex[] computeComplexCoefficients(
            DoubleUnaryOperator func, double period, int nHarmonics, int nSubintervals) {
        validatePositive(period, "period");
        double omega0 = (2.0 * Math.PI) / period;
        double eps = 1e-9;
        Complex[] coeffs = new Complex[2 * nHarmonics + 1];
        for (int k = -nHarmonics; k <= nHarmonics; k++) {
            final double wk = k * omega0;
            double re = (1.0 / period)
                    * integrateSimpson(t -> func.applyAsDouble(t) * Math.cos(wk * t), 0.0, period, nSubintervals, eps);
            double im = (1.0 / period)
                    * integrateSimpson(t -> -func.applyAsDouble(t) * Math.sin(wk * t), 0.0, period, nSubintervals, eps);
            coeffs[k + nHarmonics] = new Complex(re, im);
        }
        return coeffs;
    }

    /**
     * Faktor sigma Lanczos: sigma_k = sin(pi * k / (N + 1)) / (pi * k / (N + 1)).
     */
    public static double lanczosSigmaFactor(int k, int nHarmonics) {
        if (k == 0) return 1.0;
        double arg = (Math.PI * k) / (nHarmonics + 1.0);
        return Math.sin(arg) / arg;
    }

    /**
     * Mengevaluasi Deret Fourier trigonometri S_N(t) pada titik waktu t.
     */
    public static double evaluateFourierSeries(double t, FourierCoefficients coeffs, boolean useLanczos) {
        int n = coeffs.ak.length;
        double total = 0.5 * coeffs.a0;
        for (int i = 0; i < n; i++) {
            int k = i + 1;
            double w = useLanczos ? lanczosSigmaFactor(k, n) : 1.0;
            double theta = k * coeffs.omega0 * t;
            total += w * (coeffs.ak[i] * Math.cos(theta) + coeffs.bk[i] * Math.sin(theta));
        }
        return total;
    }

    /**
     * Memverifikasi Teorema Parseval antara daya domain waktu dan domain frekuensi.
     */
    public static ParsevalResult verifyParseval(
            DoubleUnaryOperator func, FourierCoefficients coeffs, int nSubintervals) {
        double timePower = (1.0 / coeffs.period)
                * integrateSimpson(t -> {
                    double v = func.applyAsDouble(t);
                    return v * v;
                }, 0.0, coeffs.period, nSubintervals, 1e-9);
        double sumSq = 0.0;
        for (int i = 0; i < coeffs.ak.length; i++) {
            sumSq += coeffs.ak[i] * coeffs.ak[i] + coeffs.bk[i] * coeffs.bk[i];
        }
        double freqPower = Math.pow(0.5 * coeffs.a0, 2) + 0.5 * sumSq;
        return new ParsevalResult(timePower, freqPower);
    }

    /**
     * Menghitung metrik galat ISE, MSE, RMSE, dan SNR (dB) pada [0, T].
     */
    public static ErrorMetrics computeErrorMetrics(
            DoubleUnaryOperator func, FourierCoefficients coeffs, int nSubintervals, boolean useLanczos) {
        double ise = integrateSimpson(t -> {
            double diff = func.applyAsDouble(t) - evaluateFourierSeries(t, coeffs, useLanczos);
            return diff * diff;
        }, 0.0, coeffs.period, nSubintervals, 1e-9);
        double signalEnergy = integrateSimpson(t -> {
            double v = func.applyAsDouble(t);
            return v * v;
        }, 0.0, coeffs.period, nSubintervals, 1e-9);
        double mse = ise / coeffs.period;
        double rmse = Math.sqrt(Math.max(mse, 0.0));
        double snrDb = (ise > 1e-18 && signalEnergy > 0.0)
                ? 10.0 * Math.log10(signalEnergy / ise)
                : Double.POSITIVE_INFINITY;
        return new ErrorMetrics(ise, mse, rmse, snrDb);
    }

    /** Pengujian pembantu untuk memeriksa selisih nilai dalam batas toleransi. */
    private static void assertClose(double actual, double expected, double tol, String label) {
        double err = Math.abs(actual - expected);
        if (err > tol) {
            throw new AssertionError(String.format(
                    Locale.US,
                    "[GAGAL] %s: actual=%.10f, expected=%.10f, err=%.3e > tol=%.3e",
                    label, actual, expected, err, tol));
        }
    }

    /**
     * Self-test mandiri untuk seluruh fungsi Library Deret Fourier (Java).
     */
    public static void main(String[] args) {
        // 1. Uji koefisien gelombang gigi gergaji vs eksak b_k = 2A/(k*pi)
        double T = 0.0002;
        double A = 1.0;
        DoubleUnaryOperator saw = t -> sawtoothWave(t, A, T, 0.0);
        FourierCoefficients sawCoeffs = computeFourierCoefficients(saw, T, 6, 2000);
        assertClose(sawCoeffs.a0, 0.0, 1e-8, "Sawtooth a0");
        double maxSawErr = 0.0;
        for (int k = 1; k <= 6; k++) {
            double exactBk = (2.0 * A) / (k * Math.PI);
            assertClose(sawCoeffs.ak[k - 1], 0.0, 1e-8, "Sawtooth a_" + k);
            assertClose(sawCoeffs.bk[k - 1], exactBk, 1e-8, "Sawtooth b_" + k);
            maxSawErr = Math.max(maxSawErr, Math.abs(sawCoeffs.bk[k - 1] - exactBk));
        }

        // 2. Uji koefisien gelombang kotak vs eksak 4A/(k*pi) untuk k ganjil
        DoubleUnaryOperator sq = t -> squareWave(t, 1.0, 1.0, 0.0);
        FourierCoefficients sqCoeffs = computeFourierCoefficients(sq, 1.0, 7, 2000);
        for (int k = 1; k <= 7; k++) {
            double exactBk = (k % 2 == 1) ? (4.0 / (k * Math.PI)) : 0.0;
            assertClose(sqCoeffs.bk[k - 1], exactBk, 1e-7, "Square b_" + k);
        }

        // 3. Uji koefisien gelombang segitiga vs eksak 8A/(pi^2*k^2)
        DoubleUnaryOperator tri = t -> triangleWave(t, 2.0, 2.0, 0.0);
        FourierCoefficients triCoeffs = computeFourierCoefficients(tri, 2.0, 5, 2000);
        for (int k = 1; k <= 5; k++) {
            double exactAk = (k % 2 == 1) ? (16.0 / (Math.PI * Math.PI * k * k)) : 0.0;
            assertClose(triCoeffs.ak[k - 1], exactAk, 1e-8, "Triangle a_" + k);
        }

        // 4. Uji Parseval & kesetaraan eksponensial kompleks pada polinomial trigonometri
        double Tp = 2.0 * Math.PI;
        DoubleUnaryOperator poly = t -> 1.2 + 2.0 * Math.cos(t) - 1.5 * Math.sin(2.0 * t);
        FourierCoefficients polyCoeffs = computeFourierCoefficients(poly, Tp, 4, 1000);
        ParsevalResult pv = verifyParseval(poly, polyCoeffs, 1000);
        assertClose(pv.absDiff, 0.0, 1e-9, "Parseval polinomial trigonometri");

        Complex[] comp = computeComplexCoefficients(poly, Tp, 4, 1000);
        assertClose(comp[4].re, 0.5 * polyCoeffs.a0, 1e-9, "C_0 real");
        assertClose(comp[5].re, 0.5 * polyCoeffs.ak[0], 1e-9, "C_1 real");
        assertClose(comp[6].im, -0.5 * polyCoeffs.bk[1], 1e-9, "C_2 imag");

        // 5. Uji metrik galat pendengaran (N=4)
        FourierCoefficients hearCoeffs = computeFourierCoefficients(saw, T, 4, 2000);
        ErrorMetrics metrics = computeErrorMetrics(saw, hearCoeffs, 2000, false);
        assertClose(metrics.rmse, Math.sqrt(metrics.mse), 1e-12, "Konsistensi RMSE");

        System.out.printf(
                Locale.US,
                "[PASS] Java Fourier Series Math Library | MaxSawErr=%.2e | ParsevalDiff=%.2e | HearRMSE=%.6f | SNR=%.2f dB%n",
                maxSawErr, pv.absDiff, metrics.rmse, metrics.snrDb);
    }
}
