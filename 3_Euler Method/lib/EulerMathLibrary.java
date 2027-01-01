/**
 * EulerMathLibrary.java
 * Pustaka matematis mandiri Metode Euler Eksplisit dan Symplectic untuk Simulasi Gerak Pegas (Java).
 *
 * RUMUS MATEMATIS:
 * - Gerak Pegas Euler Eksplisit:
 *     x_{i+1} = x_i + h * v_i
 *     v_{i+1} = v_i + h * a_i
 *     a_{i+1} = -(k / m) * x_{i+1}
 * - Solusi Eksak Gerak Pegas:
 *     x(t) = x_0 * cos(sqrt(k / m) * t)
 * - Energi Mekanik Total:
 *     E(t) = 0.5 * m * v^2 + 0.5 * k * x^2
 */

import java.util.Locale;

public class EulerMathLibrary {

    /** Menjalankan simulasi gerak pegas dengan Metode Euler Eksplisit; mengembalikan {t, x, v}. */
    public static double[][] solveSpringEuler(double k, double m, double x0, double v0, double tMax, double h) {
        if (k <= 0.0 || m <= 0.0 || h <= 0.0 || tMax <= 0.0) {
            throw new IllegalArgumentException("Parameter k, m, tMax, dan h harus positif.");
        }
        int n = (int) Math.floor(tMax / h);
        double[] ts = new double[n + 1];
        double[] xs = new double[n + 1];
        double[] vs = new double[n + 1];

        double t = 0.0, x = x0, v = v0;
        double a = -(k / m) * x;
        ts[0] = t;
        xs[0] = x;
        vs[0] = v;

        for (int i = 1; i <= n; i++) {
            x = x + h * v;
            v = v + h * a;
            a = -(k / m) * x;
            t = t + h;
            ts[i] = t;
            xs[i] = x;
            vs[i] = v;
        }
        return new double[][] { ts, xs, vs };
    }

    /** Menjalankan simulasi gerak pegas dengan Euler Semi-Implisit (Symplectic). */
    public static double[][] solveSpringSymplectic(double k, double m, double x0, double v0, double tMax, double h) {
        int n = (int) Math.floor(tMax / h);
        double[] ts = new double[n + 1];
        double[] xs = new double[n + 1];
        double[] vs = new double[n + 1];

        double t = 0.0, x = x0, v = v0;
        ts[0] = t;
        xs[0] = x;
        vs[0] = v;

        for (int i = 1; i <= n; i++) {
            double a = -(k / m) * x;
            v = v + h * a;
            x = x + h * v;
            t = t + h;
            ts[i] = t;
            xs[i] = x;
            vs[i] = v;
        }
        return new double[][] { ts, xs, vs };
    }

    /** Menghitung RMSE posisi numerik terhadap solusi eksak x(t) = x0 * cos(sqrt(k/m) * t). */
    public static double springRmse(double[] ts, double[] xs, double k, double m, double x0) {
        double omega = Math.sqrt(k / m);
        double sse = 0.0;
        for (int i = 0; i < ts.length; i++) {
            double err = xs[i] - x0 * Math.cos(omega * ts[i]);
            sse += err * err;
        }
        return Math.sqrt(sse / ts.length);
    }

    /** Pengujian otomatis simulasi gerak pegas Metode Euler pada berbagai langkah waktu. */
    public static void main(String[] args) {
        double k = 10.0, m = 0.1, x0 = 0.2, v0 = 0.0, tMax = 2.0 * Math.PI;
        double[][] res001 = solveSpringEuler(k, m, x0, v0, tMax, 0.001);
        double rmse001 = springRmse(res001[0], res001[1], k, m, x0);

        double[][] resSym = solveSpringSymplectic(k, m, x0, v0, tMax, 0.01);
        int last = resSym[1].length - 1;
        double e0 = 0.5 * k * x0 * x0;
        double eSym = 0.5 * m * resSym[2][last] * resSym[2][last] + 0.5 * k * resSym[1][last] * resSym[1][last];
        double driftPct = Math.abs(eSym - e0) / e0 * 100.0;

        if (!(rmse001 < 0.035 && driftPct < 5.0)) {
            throw new AssertionError("Pengujian Euler Gerak Pegas gagal.");
        }
        System.out.printf(
            Locale.US,
            "[PASS] Java Euler Math Library | RMSE(h=0.001)=%.3e | Symplectic Energy Drift=%.2f%%%n",
            rmse001, driftPct
        );
    }
}
