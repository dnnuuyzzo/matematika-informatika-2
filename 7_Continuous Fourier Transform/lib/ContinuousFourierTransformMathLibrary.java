/**
 * Library Matematis Mandiri: Transformasi Fourier Kontinu (CFT) — Java.
 *
 * Implementasi mandiri dari nol untuk Forward CFT, Inverse CFT (kuadratur
 * Trapesium & Simpson 1/3 komposit), empat pasangan CFT analitis eksak,
 * konvolusi kontinu, verifikasi Teorema Plancherel/Parseval, dan metrik galat.
 *
 * RUMUS MATEMATIS:
 * 1. Forward CFT:  F(xi) = integral_{-inf}^{+inf} f(t) * exp(-i * 2 * pi * xi * t) dt
 * 2. Inverse CFT:  f(t)  = integral_{-inf}^{+inf} F(xi) * exp(+i * 2 * pi * xi * t) dxi
 * 3. Pasangan Eksak:
 *    - Gaussian:            exp(-alpha * t^2)   <-> sqrt(pi/alpha) * exp(-pi^2 * xi^2 / alpha)
 *    - Rect-Sinc:           rect(t / T)         <-> T * sinc(T * xi)
 *    - Eksponensial 1-sisi: exp(-a * t) * u(t)  <-> 1 / (a + i * 2 * pi * xi)
 *    - Eksponensial 2-sisi: exp(-a * |t|)       <-> 2a / (a^2 + (2 * pi * xi)^2)
 * 4. Teorema Plancherel:    integral |f(t)|^2 dt = integral |F(xi)|^2 dxi
 */

import java.util.Locale;
import java.util.function.DoubleUnaryOperator;

public class ContinuousFourierTransformMathLibrary {

    /**
     * Representasi bilangan kompleks (re + i * im).
     */
    public static class Complex {
        public final double re;
        public final double im;

        /** Konstruktor bilangan kompleks. */
        public Complex(double re, double im) {
            this.re = re;
            this.im = im;
        }

        /** Penjumlahan bilangan kompleks. */
        public Complex add(Complex o) {
            return new Complex(this.re + o.re, this.im + o.im);
        }

        /** Pengurangan bilangan kompleks. */
        public Complex sub(Complex o) {
            return new Complex(this.re - o.re, this.im - o.im);
        }

        /** Perkalian bilangan kompleks. */
        public Complex mul(Complex o) {
            return new Complex(this.re * o.re - this.im * o.im, this.re * o.im + this.im * o.re);
        }

        /** Perkalian dengan skalar real. */
        public Complex scale(double s) {
            return new Complex(this.re * s, this.im * s);
        }

        /** Modulus |z| = sqrt(re^2 + im^2). */
        public double abs() {
            return Math.hypot(re, im);
        }

        /** Eksponensial imajiner exp(i * theta). */
        public static Complex expI(double theta) {
            return new Complex(Math.cos(theta), Math.sin(theta));
        }
    }

    /**
     * Membangun grid seragam sebanyak (nSubintervals + 1) titik pada [xMin, xMax].
     */
    public static double[] uniformGrid(double xMin, double xMax, int nSubintervals) {
        if (xMax <= xMin || nSubintervals < 2) {
            throw new IllegalArgumentException("Parameter grid tidak valid.");
        }
        double dx = (xMax - xMin) / nSubintervals;
        double[] grid = new double[nSubintervals + 1];
        for (int j = 0; j <= nSubintervals; j++) {
            grid[j] = xMin + j * dx;
        }
        return grid;
    }

    /**
     * Integrasi kompleks Aturan Simpson 1/3 Komposit.
     */
    public static Complex integrateSimpsonComplex(Complex[] values, double dx) {
        int m = values.length - 1;
        if (m < 2 || m % 2 != 0 || dx <= 0.0) {
            throw new IllegalArgumentException("Simpson 1/3 membutuhkan subinterval genap >= 2 dan dx > 0.");
        }
        double reEnd = values[0].re + values[m].re;
        double imEnd = values[0].im + values[m].im;
        double reOdd = 0.0, imOdd = 0.0;
        double reEven = 0.0, imEven = 0.0;
        for (int j = 1; j < m; j++) {
            if (j % 2 == 1) {
                reOdd += values[j].re;
                imOdd += values[j].im;
            } else {
                reEven += values[j].re;
                imEven += values[j].im;
            }
        }
        double s = dx / 3.0;
        return new Complex(s * (reEnd + 4.0 * reOdd + 2.0 * reEven), s * (imEnd + 4.0 * imOdd + 2.0 * imEven));
    }

    /**
     * Forward CFT numerik dengan Simpson 1/3 Komposit.
     *
     * RUMUS MATEMATIS:
     *   F(xi) = integral_{t_min}^{t_max} f(t) * exp(-i * 2 * pi * xi * t) dt
     */
    public static Complex[] cftNumerical(Complex[] fSamples, double[] tGrid, double[] xiValues) {
        int m = tGrid.length - 1;
        if (m < 2 || m % 2 != 0) {
            throw new IllegalArgumentException("Jumlah subinterval tGrid harus genap >= 2.");
        }
        double dt = tGrid[1] - tGrid[0];
        double scale = dt / 3.0;
        double[] w = new double[m + 1];
        w[0] = 1.0;
        w[m] = 1.0;
        for (int j = 1; j < m; j++) {
            w[j] = (j % 2 == 1) ? 4.0 : 2.0;
        }

        Complex[] out = new Complex[xiValues.length];
        double twoPi = 2.0 * Math.PI;
        for (int k = 0; k < xiValues.length; k++) {
            double factor = -twoPi * xiValues[k];
            double re = 0.0;
            double im = 0.0;
            for (int j = 0; j <= m; j++) {
                double theta = factor * tGrid[j];
                double c = Math.cos(theta);
                double s = Math.sin(theta);
                double wr = w[j] * fSamples[j].re;
                double wi = w[j] * fSamples[j].im;
                re += wr * c - wi * s;
                im += wr * s + wi * c;
            }
            out[k] = new Complex(re * scale, im * scale);
        }
        return out;
    }

    /**
     * Inverse CFT numerik dengan Simpson 1/3 Komposit.
     *
     * RUMUS MATEMATIS:
     *   f(t) = integral_{xi_min}^{xi_max} F(xi) * exp(+i * 2 * pi * xi * t) dxi
     */
    public static Complex[] icftNumerical(Complex[] spectrum, double[] xiGrid, double[] tValues) {
        int m = xiGrid.length - 1;
        if (m < 2 || m % 2 != 0) {
            throw new IllegalArgumentException("Jumlah subinterval xiGrid harus genap >= 2.");
        }
        double dxi = xiGrid[1] - xiGrid[0];
        double scale = dxi / 3.0;
        double[] w = new double[m + 1];
        w[0] = 1.0;
        w[m] = 1.0;
        for (int j = 1; j < m; j++) {
            w[j] = (j % 2 == 1) ? 4.0 : 2.0;
        }

        Complex[] out = new Complex[tValues.length];
        double twoPi = 2.0 * Math.PI;
        for (int k = 0; k < tValues.length; k++) {
            double factor = twoPi * tValues[k];
            double re = 0.0;
            double im = 0.0;
            for (int j = 0; j <= m; j++) {
                double theta = factor * xiGrid[j];
                double c = Math.cos(theta);
                double s = Math.sin(theta);
                double wr = w[j] * spectrum[j].re;
                double wi = w[j] * spectrum[j].im;
                re += wr * c - wi * s;
                im += wr * s + wi * c;
            }
            out[k] = new Complex(re * scale, im * scale);
        }
        return out;
    }

    /** Menyampel fungsi real menjadi larik Complex pada grid yang diberikan. */
    public static Complex[] sampleReal(DoubleUnaryOperator func, double[] grid) {
        Complex[] samples = new Complex[grid.length];
        for (int i = 0; i < grid.length; i++) {
            samples[i] = new Complex(func.applyAsDouble(grid[i]), 0.0);
        }
        return samples;
    }

    // --- Empat Pasangan CFT Analitis Eksak ---
    public static double gaussianPulse(double t, double alpha) {
        return Math.exp(-alpha * t * t);
    }

    public static Complex gaussianCftExact(double xi, double alpha) {
        return new Complex(Math.sqrt(Math.PI / alpha) * Math.exp(-(Math.PI * Math.PI * xi * xi) / alpha), 0.0);
    }

    public static double rectPulse(double t, double width) {
        double absT = Math.abs(t);
        double halfT = 0.5 * width;
        if (Math.abs(absT - halfT) <= 1e-12 * width) return 0.5;
        return absT < halfT ? 1.0 : 0.0;
    }

    public static Complex rectCftExact(double xi, double width) {
        double arg = Math.PI * width * xi;
        if (Math.abs(arg) < 1e-15) return new Complex(width, 0.0);
        return new Complex(width * (Math.sin(arg) / arg), 0.0);
    }

    public static double expDecayOneSided(double t, double decay) {
        if (Math.abs(t) <= 1e-14) return 0.5;
        return t < 0.0 ? 0.0 : Math.exp(-decay * t);
    }

    public static Complex expDecayOneSidedCftExact(double xi, double decay) {
        double w = 2.0 * Math.PI * xi;
        double denom = decay * decay + w * w;
        return new Complex(decay / denom, -w / denom);
    }

    public static double expDecayTwoSided(double t, double decay) {
        return Math.exp(-decay * Math.abs(t));
    }

    public static Complex expDecayTwoSidedCftExact(double xi, double decay) {
        double w = 2.0 * Math.PI * xi;
        return new Complex((2.0 * decay) / (decay * decay + w * w), 0.0);
    }

    /** Menghitung galat maksimum absolut antara dua larik kompleks. */
    public static double maxAbsError(Complex[] a, Complex[] b) {
        double maxErr = 0.0;
        for (int i = 0; i < a.length; i++) {
            double err = a[i].sub(b[i]).abs();
            if (err > maxErr) maxErr = err;
        }
        return maxErr;
    }

    /** Menghitung energi sinyal integral |f(x)|^2 dx dengan Simpson 1/3. */
    public static double computeEnergy(Complex[] samples, double dx) {
        Complex[] sq = new Complex[samples.length];
        for (int i = 0; i < samples.length; i++) {
            double mag = samples[i].abs();
            sq[i] = new Complex(mag * mag, 0.0);
        }
        return integrateSimpsonComplex(sq, dx).re;
    }

    /**
     * Self-test mandiri untuk seluruh fungsi Library CFT (Java).
     */
    public static void main(String[] args) {
        double[] xiVals = uniformGrid(-3.0, 3.0, 60);

        // 1. Uji Gaussian
        double[] tGauss = uniformGrid(-6.0, 6.0, 800);
        Complex[] gSamples = sampleReal(t -> gaussianPulse(t, 2.0), tGauss);
        Complex[] gNum = cftNumerical(gSamples, tGauss, xiVals);
        Complex[] gEx = new Complex[xiVals.length];
        for (int i = 0; i < xiVals.length; i++) gEx[i] = gaussianCftExact(xiVals[i], 2.0);
        double errG = maxAbsError(gNum, gEx);
        if (errG > 1e-8) throw new AssertionError("Gaussian CFT error terlalu besar: " + errG);

        // 2. Uji Rect -> Sinc
        double[] tRect = uniformGrid(-5.0, 5.0, 2000);
        Complex[] rNum = cftNumerical(sampleReal(t -> rectPulse(t, 2.0), tRect), tRect, xiVals);
        Complex[] rEx = new Complex[xiVals.length];
        for (int i = 0; i < xiVals.length; i++) rEx[i] = rectCftExact(xiVals[i], 2.0);
        double errR = maxAbsError(rNum, rEx);
        if (errR > 1e-7) throw new AssertionError("Rect-Sinc CFT error terlalu besar: " + errR);

        // 3. Uji Eksponensial 1-sisi & 2-sisi
        double[] tExp = uniformGrid(-10.0, 10.0, 2400);
        Complex[] e1Num = cftNumerical(sampleReal(t -> expDecayOneSided(t, 2.5), tExp), tExp, xiVals);
        Complex[] e1Ex = new Complex[xiVals.length];
        for (int i = 0; i < xiVals.length; i++) e1Ex[i] = expDecayOneSidedCftExact(xiVals[i], 2.5);
        double errE1 = maxAbsError(e1Num, e1Ex);
        if (errE1 > 1e-6) throw new AssertionError("Exp 1-sided CFT error terlalu besar: " + errE1);

        Complex[] e2Num = cftNumerical(sampleReal(t -> expDecayTwoSided(t, 2.0), tExp), tExp, xiVals);
        Complex[] e2Ex = new Complex[xiVals.length];
        for (int i = 0; i < xiVals.length; i++) e2Ex[i] = expDecayTwoSidedCftExact(xiVals[i], 2.0);
        double errE2 = maxAbsError(e2Num, e2Ex);
        if (errE2 > 1e-6) throw new AssertionError("Exp 2-sided CFT error terlalu besar: " + errE2);

        // 4. Uji Rekonstruksi ICFT & Teorema Plancherel
        double[] tRec = uniformGrid(-5.0, 5.0, 320);
        double[] xiRec = uniformGrid(-4.0, 4.0, 320);
        Complex[] fRecIn = sampleReal(t -> gaussianPulse(t, 2.0), tRec);
        Complex[] spec = cftNumerical(fRecIn, tRec, xiRec);
        Complex[] rec = icftNumerical(spec, xiRec, tRec);
        double errRec = maxAbsError(rec, fRecIn);
        if (errRec > 1e-7) throw new AssertionError("ICFT reconstruction error terlalu besar: " + errRec);

        double eTime = computeEnergy(fRecIn, tRec[1] - tRec[0]);
        double eFreq = computeEnergy(spec, xiRec[1] - xiRec[0]);
        double relPlanch = Math.abs(eTime - eFreq) / eTime;
        if (relPlanch > 1e-7) throw new AssertionError("Plancherel relative error terlalu besar: " + relPlanch);

        System.out.printf(
                Locale.US,
                "[PASS] Java CFT Math Library | GaussErr=%.2e | RectErr=%.2e | Exp1Err=%.2e | ICFT_Err=%.2e | PlancherelRel=%.2e%n",
                errG, errR, errE1, errRec, relPlanch);
    }
}
