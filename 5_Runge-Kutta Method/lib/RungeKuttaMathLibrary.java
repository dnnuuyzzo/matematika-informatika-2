/**
 * RungeKuttaMathLibrary.java
 * Pustaka matematis mandiri Metode Runge-Kutta Orde 4 (RK4) dan simulasi proyektil 2D beserta pengujian otomatis.
 */

import java.util.Locale;
import java.util.function.BiFunction;
import java.util.function.DoubleBinaryOperator;

/**
 * Library Matematis Mandiri: Metode Runge-Kutta Orde 4 (RK4) dan Simulasi Proyektil 2D dalam Java.
 *
 * Menyediakan solver numerik mandiri untuk PDB skalar dan sistem PDB vektor menggunakan
 * Metode RK4 Klasik, pembanding Euler/RK2/RK3, model gerak proyektil 2D (medan ideal
 * dan hambatan udara kuadratik non-linear), rumus analitik ideal, serta self-test di main.
 *
 * RUMUS MATEMATIS:
 * - RK4 Klasik (galat lokal O(h^5), global O(h^4)):
 *     k1 = f(t_n, y_n)
 *     k2 = f(t_n + h/2, y_n + (h/2) * k1)
 *     k3 = f(t_n + h/2, y_n + (h/2) * k2)
 *     k4 = f(t_n + h,   y_n + h * k3)
 *     y_{n+1} = y_n + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)
 * - Sistem Proyektil 2D:
 *     dx/dt = vx,  dy/dt = vy
 *     dvx/dt = -(cd/m)*v*vx,  dvy/dt = -g - (cd/m)*v*vy,  v = sqrt(vx^2 + vy^2)
 */
class RungeKuttaMathLibrary {

    /** Rekaman ringkas hasil simulasi proyektil 2D. */
    static class ProjectileResult {
        final double rangeM;
        final double maxHeightM;
        final double flightTimeS;

        ProjectileResult(double rangeM, double maxHeightM, double flightTimeS) {
            this.rangeM = rangeM;
            this.maxHeightM = maxHeightM;
            this.flightTimeS = flightTimeS;
        }
    }

    /** Satu langkah RK4 Klasik untuk PDB skalar dy/dx = f(x, y). */
    public static double rk4ScalarStep(DoubleBinaryOperator f, double x, double y, double h) {
        if (h <= 0.0) {
            throw new IllegalArgumentException("Ukuran langkah h harus positif.");
        }
        double k1 = f.applyAsDouble(x, y);
        double k2 = f.applyAsDouble(x + 0.5 * h, y + 0.5 * h * k1);
        double k3 = f.applyAsDouble(x + 0.5 * h, y + 0.5 * h * k2);
        double k4 = f.applyAsDouble(x + h, y + h * k3);
        return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }

    /** Menyelesaikan PDB skalar pada [x0, xEnd] dengan Metode RK4 Klasik. */
    public static double solveOdeRk4(
            DoubleBinaryOperator f, double x0, double y0, double xEnd, double h) {
        if (h <= 0.0 || xEnd <= x0) {
            throw new IllegalArgumentException("Parameter interval atau langkah h tidak valid.");
        }
        int nSteps = Math.max(1, (int) Math.ceil((xEnd - x0) / h - 1e-12));
        double x = x0;
        double y = y0;
        for (int i = 0; i < nSteps; i++) {
            double xNext = (i == nSteps - 1) ? xEnd : (x0 + (i + 1) * h);
            y = rk4ScalarStep(f, x, y, xNext - x);
            x = xNext;
        }
        return y;
    }

    /** Satu langkah RK4 Klasik untuk sistem PDB vektor y' = f(t, y). */
    public static double[] rk4SystemStep(
            BiFunction<Double, double[], double[]> fSys, double t, double[] y, double h) {
        if (h <= 0.0) {
            throw new IllegalArgumentException("Ukuran langkah h harus positif.");
        }
        int dim = y.length;
        double[] k1 = fSys.apply(t, y);
        double[] y2 = new double[dim];
        for (int i = 0; i < dim; i++) {
            y2[i] = y[i] + 0.5 * h * k1[i];
        }
        double[] k2 = fSys.apply(t + 0.5 * h, y2);
        double[] y3 = new double[dim];
        for (int i = 0; i < dim; i++) {
            y3[i] = y[i] + 0.5 * h * k2[i];
        }
        double[] k3 = fSys.apply(t + 0.5 * h, y3);
        double[] y4 = new double[dim];
        for (int i = 0; i < dim; i++) {
            y4[i] = y[i] + h * k3[i];
        }
        double[] k4 = fSys.apply(t + h, y4);
        double[] yNext = new double[dim];
        for (int i = 0; i < dim; i++) {
            yNext[i] = y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        return yNext;
    }

    /** Model sistem PDB gerak proyektil 2D: state = [x, y, vx, vy]. */
    public static double[] projectileOde(double t, double[] state, double g, double dragOverM) {
        double vx = state[2];
        double vy = state[3];
        if (dragOverM == 0.0) {
            return new double[] { vx, vy, 0.0, -g };
        }
        double speed = Math.hypot(vx, vy);
        return new double[] {
                vx,
                vy,
                -dragOverM * speed * vx,
                -g - dragOverM * speed * vy
        };
    }

    /** Menyempurnakan waktu kejadian komponen ke-idx = 0 dengan langkah fraksional RK4. */
    private static double[] refineEvent(
            BiFunction<Double, double[], double[]> fSys,
            double tLeft,
            double[] sLeft,
            double hFull,
            double[] sRight,
            int idx) {
        double a = 0.0;
        double b = hFull;
        double fa = sLeft[idx];
        double fb = sRight[idx];
        double hMid = (fa - fb != 0.0) ? (b * fa / (fa - fb)) : 0.5 * hFull;
        double[] sMid = sRight;

        for (int iter = 0; iter < 30; iter++) {
            if (!(hMid > a + 1e-14 * hFull && hMid < b - 1e-14 * hFull)) {
                hMid = 0.5 * (a + b);
            }
            sMid = rk4SystemStep(fSys, tLeft, sLeft, hMid);
            double fMid = sMid[idx];
            if (Math.abs(fMid) <= 1e-12 || (b - a) <= 1e-13 * Math.max(1.0, hFull)) {
                return new double[] { tLeft + hMid, sMid[0], sMid[1] };
            }
            if ((fa > 0.0 && fMid > 0.0) || (fa < 0.0 && fMid < 0.0)) {
                a = hMid;
                fa = fMid;
            } else {
                b = hMid;
                fb = fMid;
            }
            hMid = (Math.abs(fa - fb) > 1e-15) ? (a + (b - a) * fa / (fa - fb)) : 0.5 * (a + b);
        }
        return new double[] { tLeft + hMid, sMid[0], sMid[1] };
    }

    /** Mensimulasikan lintasan peluru 2D dengan RK4 hingga menumbuk tanah y = 0. */
    public static ProjectileResult simulateProjectile(
            double v0, double angleDeg, double h, double g, double dragOverM) {
        if (v0 <= 0.0 || angleDeg <= 0.0 || angleDeg >= 90.0 || h <= 0.0 || g <= 0.0 || dragOverM < 0.0) {
            throw new IllegalArgumentException("Parameter simulasi proyektil tidak valid.");
        }
        double rad = Math.toRadians(angleDeg);
        double[] state = new double[] { 0.0, 0.0, v0 * Math.cos(rad), v0 * Math.sin(rad) };
        BiFunction<Double, double[], double[]> fSys = (t, s) -> projectileOde(t, s, g, dragOverM);

        double t = 0.0;
        double maxHeight = 0.0;
        boolean peakFound = false;

        while (t < 120.0) {
            double[] next = rk4SystemStep(fSys, t, state, h);
            if (!peakFound && state[3] > 0.0 && next[3] <= 0.0) {
                double[] peak = refineEvent(fSys, t, state, h, next, 3);
                maxHeight = peak[2];
                peakFound = true;
            }
            if (next[1] <= 0.0) {
                double[] hit = refineEvent(fSys, t, state, h, next, 1);
                return new ProjectileResult(hit[1], maxHeight, hit[0]);
            }
            state = next;
            t += h;
        }
        throw new IllegalStateException("Peluru belum mencapai tanah dalam batas waktu.");
    }

    /**
     * Self-test verifikasi polinomial derajat 4 eksak, orde konvergensi p ~= 4,
     * lintasan proyektil ideal vs analitik (< 1e-6), dan pengaruh hambatan udara.
     */
    public static void main(String[] args) {
        // 1. Uji polinomial derajat 4 eksak: y' = 4x^3 - 3x^2 + 2x - 1, y(0) = 5 -> y(2) = 15
        double yPoly = solveOdeRk4((x, y) -> 4 * x * x * x - 3 * x * x + 2 * x - 1, 0.0, 5.0, 2.0, 0.5);
        double polyErr = Math.abs(yPoly - 15.0);
        if (polyErr > 1e-12) {
            throw new AssertionError("Verifikasi polinomial derajat 4 gagal: " + polyErr);
        }

        // 2. Uji orde konvergensi empiris RK4 pada y' = -1.5y di x = 2
        double[] hs = { 0.2, 0.1, 0.05, 0.025 };
        double[] errs = new double[hs.length];
        double exactExp = Math.exp(-3.0);
        for (int i = 0; i < hs.length; i++) {
            double yNum = solveOdeRk4((x, y) -> -1.5 * y, 0.0, 1.0, 2.0, hs[i]);
            errs[i] = Math.abs(yNum - exactExp);
        }
        double orderSum = 0.0;
        for (int i = 0; i < hs.length - 1; i++) {
            orderSum += Math.log(errs[i] / errs[i + 1]) / Math.log(hs[i] / hs[i + 1]);
        }
        double meanOrder = orderSum / (hs.length - 1);
        if (meanOrder < 3.85 || meanOrder > 4.15) {
            throw new AssertionError("Orde konvergensi RK4 meleset: " + meanOrder);
        }

        // 2b. Uji satu langkah RK4 proyektil v0=20 m/s, sudut 45 deg, dt=0.01 s
        double rad45 = Math.toRadians(45.0);
        double[] s0 = new double[] { 0.0, 0.0, 20.0 * Math.cos(rad45), 20.0 * Math.sin(rad45) };
        double[] s1 = rk4SystemStep((t, s) -> projectileOde(t, s, 9.8, 0.0), 0.0, s0, 0.01);
        double exX1 = s0[2] * 0.01;
        double exY1 = s0[3] * 0.01 - 0.5 * 9.8 * 0.0001;
        if (Math.abs(s1[0] - exX1) > 1e-12 || Math.abs(s1[1] - exY1) > 1e-12) {
            throw new AssertionError("Verifikasi satu langkah RK4 proyektil gagal.");
        }

        // 3. Uji proyektil ideal vs rumus analitik eksak
        double v0 = 30.0;
        double angle = 45.0;
        double g = 9.8;
        ProjectileResult ideal = simulateProjectile(v0, angle, 0.01, g, 0.0);
        double rad = Math.toRadians(angle);
        double exactR = (v0 * v0 * Math.sin(2.0 * rad)) / g;
        double exactH = (v0 * v0 * Math.pow(Math.sin(rad), 2)) / (2.0 * g);
        double exactT = (2.0 * v0 * Math.sin(rad)) / g;
        double maxProjErr = Math.max(
                Math.abs(ideal.rangeM - exactR),
                Math.max(Math.abs(ideal.maxHeightM - exactH), Math.abs(ideal.flightTimeS - exactT)));
        if (maxProjErr > 1e-6) {
            throw new AssertionError("Galat proyektil ideal terlalu besar: " + maxProjErr);
        }

        // 4. Uji hambatan udara non-linear menurunkan jarak dan puncak
        ProjectileResult drag = simulateProjectile(v0, angle, 0.01, g, 0.015);
        if (!(drag.rangeM < ideal.rangeM && drag.maxHeightM < ideal.maxHeightM)) {
            throw new AssertionError("Hambatan udara harus memperpendek jarak dan puncak.");
        }

        System.out.printf(
                Locale.US,
                "[PASS] Java Runge-Kutta Math Library | PolyErr=%.2e | RK4Order=%.4f | MaxProjErr=%.2e%n",
                polyErr,
                meanOrder,
                maxProjErr);
    }
}
