/**
 * HeunMathLibrary.java
 * Pustaka matematis mandiri Metode Heun (Runge-Kutta Orde 2) beserta pengujian otomatis.
 */

import java.util.Locale;
import java.util.function.BiFunction;
import java.util.function.DoubleBinaryOperator;

/**
 * Library Matematis Mandiri: Metode Heun (Runge-Kutta Orde 2 / Prediktor-Korektor) dalam Java.
 *
 * Menyediakan implementasi mandiri untuk PDB skalar, Metode Heun Iteratif, sistem PDB vektor,
 * model osilator harmonik teredam beserta solusi analitik eksak untuk tiga rezim redaman,
 * perhitungan energi mekanik, dan self-test verifikasi komprehensif pada metode main.
 *
 * RUMUS MATEMATIS:
 * - Metode Heun Skalar:
 *     k1 = f(t_n, y_n)
 *     y_pred = y_n + h * k1
 *     k2 = f(t_n + h, y_pred)
 *     y_{n+1} = y_n + (h / 2) * (k1 + k2)
 * - Sistem Osilator Harmonik Teredam (m * x'' + b * x' + k * x = 0):
 *     dx/dt = v
 *     dv/dt = -(b / m) * v - (k / m) * x
 */
class HeunMathLibrary {

    /**
     * Satu langkah Metode Heun skalar (Prediktor-Korektor orde 2).
     *
     * @param f fungsi turunan dy/dt = f(t, y)
     * @param t waktu saat ini
     * @param y nilai variabel saat ini
     * @param h ukuran langkah positif
     * @return nilai hampiran y_{n+1}
     */
    public static double heunScalarStep(DoubleBinaryOperator f, double t, double y, double h) {
        if (h <= 0.0) {
            throw new IllegalArgumentException("Ukuran langkah h harus positif.");
        }
        // Prediktor Euler eksplisit
        double k1 = f.applyAsDouble(t, y);
        double yPred = y + h * k1;
        // Korektor trapesium eksplisit
        double k2 = f.applyAsDouble(t + h, yPred);
        return y + 0.5 * h * (k1 + k2);
    }

    /**
     * Satu langkah Metode Heun Iteratif dengan pengulangan korektor hingga toleransi tol.
     *
     * @param f fungsi turunan dy/dt = f(t, y)
     * @param t waktu saat ini
     * @param y nilai variabel saat ini
     * @param h ukuran langkah positif
     * @param tol ambang konvergensi
     * @param maxIter batas maksimum iterasi korektor
     * @return nilai hampiran y_{n+1} hasil iterasi korektor
     */
    public static double heunIterativeStep(
            DoubleBinaryOperator f, double t, double y, double h, double tol, int maxIter) {
        if (h <= 0.0) {
            throw new IllegalArgumentException("Ukuran langkah h harus positif.");
        }
        double k1 = f.applyAsDouble(t, y);
        double yCurr = y + h * k1;
        for (int j = 0; j < maxIter; j++) {
            double k2 = f.applyAsDouble(t + h, yCurr);
            double yNext = y + 0.5 * h * (k1 + k2);
            if (Math.abs(yNext - yCurr) < tol) {
                return yNext;
            }
            yCurr = yNext;
        }
        return yCurr;
    }

    /**
     * Menyelesaikan PDB skalar pada interval [t0, tEnd] dengan Metode Heun standar.
     */
    public static double solveOdeHeun(
            DoubleBinaryOperator f, double t0, double y0, double tEnd, double h) {
        if (h <= 0.0 || tEnd <= t0) {
            throw new IllegalArgumentException("Parameter interval atau langkah h tidak valid.");
        }
        int nSteps = Math.max(1, (int) Math.ceil((tEnd - t0) / h - 1e-12));
        double t = t0;
        double y = y0;
        for (int i = 0; i < nSteps; i++) {
            double tNext = (i == nSteps - 1) ? tEnd : (t0 + (i + 1) * h);
            double hCurr = tNext - t;
            y = heunScalarStep(f, t, y, hCurr);
            t = tNext;
        }
        return y;
    }

    /**
     * Satu langkah Metode Heun untuk sistem PDB vektor y' = f(t, y).
     */
    public static double[] heunSystemStep(
            BiFunction<Double, double[], double[]> fSys, double t, double[] y, double h) {
        if (h <= 0.0) {
            throw new IllegalArgumentException("Ukuran langkah h harus positif.");
        }
        int dim = y.length;
        double[] k1 = fSys.apply(t, y);
        double[] yPred = new double[dim];
        for (int i = 0; i < dim; i++) {
            yPred[i] = y[i] + h * k1[i];
        }
        double[] k2 = fSys.apply(t + h, yPred);
        double[] yNext = new double[dim];
        for (int i = 0; i < dim; i++) {
            yNext[i] = y[i] + 0.5 * h * (k1[i] + k2[i]);
        }
        return yNext;
    }

    /**
     * Menyelesaikan sistem PDB vektor pada interval [t0, tEnd] dengan Metode Heun standar.
     */
    public static double[] solveSystemHeun(
            BiFunction<Double, double[], double[]> fSys,
            double t0,
            double[] y0,
            double tEnd,
            double h) {
        if (h <= 0.0 || tEnd <= t0) {
            throw new IllegalArgumentException("Parameter interval atau langkah h tidak valid.");
        }
        int nSteps = Math.max(1, (int) Math.ceil((tEnd - t0) / h - 1e-12));
        double t = t0;
        double[] y = y0.clone();
        for (int i = 0; i < nSteps; i++) {
            double tNext = (i == nSteps - 1) ? tEnd : (t0 + (i + 1) * h);
            double hCurr = tNext - t;
            y = heunSystemStep(fSys, t, y, hCurr);
            t = tNext;
        }
        return y;
    }

    /**
     * Model sistem PDB osilator harmonik teredam m*x'' + b*x' + k*x = 0.
     */
    public static double[] dampedOscillatorOde(double t, double[] state, double m, double k, double b) {
        double x = state[0];
        double v = state[1];
        return new double[] { v, -(b / m) * v - (k / m) * x };
    }

    /**
     * Solusi analitik eksak posisi x(t) dan kecepatan v(t) untuk ketiga rezim redaman.
     */
    public static double[] exactDampedOscillator(
            double t, double x0, double v0, double m, double k, double b) {
        double discriminant = b * b - 4.0 * m * k;
        double scale = Math.max(1.0, 4.0 * m * k);
        double gamma = b / (2.0 * m);

        if (Math.abs(discriminant) <= 1e-12 * scale) {
            double aCoef = x0;
            double bCoef = v0 + gamma * x0;
            double decay = Math.exp(-gamma * t);
            double x = (aCoef + bCoef * t) * decay;
            double v = (bCoef - gamma * (aCoef + bCoef * t)) * decay;
            return new double[] { x, v };
        }
        if (discriminant < 0.0) {
            double omegaD = Math.sqrt(k / m - gamma * gamma);
            double aCoef = x0;
            double bCoef = (v0 + gamma * x0) / omegaD;
            double decay = Math.exp(-gamma * t);
            double cosWt = Math.cos(omegaD * t);
            double sinWt = Math.sin(omegaD * t);
            double x = decay * (aCoef * cosWt + bCoef * sinWt);
            double v = decay * ((-gamma * aCoef + omegaD * bCoef) * cosWt
                    + (-gamma * bCoef - omegaD * aCoef) * sinWt);
            return new double[] { x, v };
        }
        double sqrtDelta = Math.sqrt(discriminant);
        double r1 = (-b + sqrtDelta) / (2.0 * m);
        double r2 = (-b - sqrtDelta) / (2.0 * m);
        double c1 = (v0 - r2 * x0) / (r1 - r2);
        double c2 = (r1 * x0 - v0) / (r1 - r2);
        double e1 = Math.exp(r1 * t);
        double e2 = Math.exp(r2 * t);
        return new double[] { c1 * e1 + c2 * e2, c1 * r1 * e1 + c2 * r2 * e2 };
    }

    /**
     * Energi mekanik total E(t) = 0.5*m*v^2 + 0.5*k*x^2.
     */
    public static double mechanicalEnergy(double x, double v, double m, double k) {
        return 0.5 * m * v * v + 0.5 * k * x * x;
    }

    /**
     * Self-test verifikasi akurasi polinomial kuadratik, orde konvergensi p ~= 2,
     * tiga rezim redaman osilator, dan validasi masukan.
     */
    public static void main(String[] args) {
        // 1. Uji polinomial kuadratik eksak: y' = 2t + 3, y(0) = 1 -> y(4) = 29
        double yPoly = solveOdeHeun((t, y) -> 2.0 * t + 3.0, 0.0, 1.0, 4.0, 0.5);
        double polyErr = Math.abs(yPoly - 29.0);
        if (polyErr > 1e-12) {
            throw new AssertionError("Verifikasi polinomial kuadratik gagal.");
        }

        // 2. Uji orde konvergensi empiris pada y' = -1.5y di t = 2
        double[] hs = { 0.2, 0.1, 0.05, 0.025 };
        double[] errs = new double[hs.length];
        double exactExp = Math.exp(-3.0);
        for (int i = 0; i < hs.length; i++) {
            double yNum = solveOdeHeun((t, y) -> -1.5 * y, 0.0, 1.0, 2.0, hs[i]);
            errs[i] = Math.abs(yNum - exactExp);
        }
        double orderSum = 0.0;
        for (int i = 0; i < hs.length - 1; i++) {
            orderSum += Math.log(errs[i] / errs[i + 1]) / Math.log(hs[i] / hs[i + 1]);
        }
        double meanOrder = orderSum / (hs.length - 1);
        if (meanOrder < 1.95 || meanOrder > 2.15) {
            throw new AssertionError("Orde konvergensi Heun di luar rentang: " + meanOrder);
        }

        // 3. Uji 3 rezim redaman osilator harmonik teredam (m = 5 kg)
        double m = 5.0;
        double k = 26.8;
        double[] bCases = { 0.9, 2.0 * Math.sqrt(m * k), 35.0 };
        double maxOscErr = 0.0;
        for (double b : bCases) {
            double[] numState = solveSystemHeun(
                    (t, s) -> dampedOscillatorOde(t, s, m, k, b),
                    0.0,
                    new double[] { 0.8, 2.0 },
                    3.0,
                    0.005);
            double[] exState = exactDampedOscillator(3.0, 0.8, 2.0, m, k, b);
            double err = Math.abs(numState[0] - exState[0]);
            maxOscErr = Math.max(maxOscErr, err);
            if (err > 1e-3) {
                throw new AssertionError("Galat osilator terlalu besar pada b=" + b);
            }
        }

        // 3b. Verifikasi satu langkah manual (x0 = 0.56, v0 = 10, h = 0.1)
        double[] step1 = heunSystemStep(
                (t, s) -> dampedOscillatorOde(t, s, 5.0, 26.8, 0.9),
                0.0,
                new double[] { 0.56, 10.0 },
                0.1);
        if (Math.abs(step1[0] - 1.535992) > 1e-9 || Math.abs(step1[1] - 9.25616144) > 1e-9) {
            throw new AssertionError("Verifikasi satu langkah manual gagal.");
        }

        // 4. Uji validasi masukan h <= 0
        boolean caught = false;
        try {
            heunScalarStep((t, y) -> -y, 0.0, 1.0, 0.0);
        } catch (IllegalArgumentException ex) {
            caught = true;
        }
        if (!caught) {
            throw new AssertionError("Validasi h <= 0 tidak melempar pengecualian.");
        }

        System.out.printf(
                Locale.US,
                "[PASS] Java Heun Math Library | PolyErr=%.2e | Order=%.4f | MaxOscErr=%.2e%n",
                polyErr,
                meanOrder,
                maxOscErr);
    }
}
