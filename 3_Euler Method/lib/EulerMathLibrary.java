/**
 * Pustaka Matematika Inti untuk Metode Euler pada Persamaan Diferensial Biasa (Java).
 *
 * Menyediakan implementasi Euler Eksplisit (Forward Euler), Euler Implisit (Backward
 * Euler melalui Newton-Raphson), Euler Termodifikasi (pembanding ringan orde 2;
 * pembahasan penuh tersedia di 3_Heun Method), solver sistem PDB 2D, estimasi orde
 * konvergensi log-log, serta self-test ketat dengan format Locale.US.
 *
 * RUMUS MATEMATIS UTAMA:
 * - Forward Euler  : y_{n+1} = y_n + h * f(x_n, y_n)
 *                    Galat lokal O(h^2), galat global O(h), stabil bila |1 + h*lambda| <= 1
 * - Backward Euler : y_{n+1} = y_n + h * f(x_{n+1}, y_{n+1})
 *                    Diselesaikan via Newton-Raphson; A-stable untuk Re(lambda) < 0
 * - Sistem Vektor  : y_{n+1} = y_n + h * f(x_n, y_n)
 * - Orde Empiris p : ln E(h) ≈ ln C + p * ln(h)
 */

import java.util.Locale;
import java.util.function.BiFunction;
import java.util.function.DoubleBinaryOperator;

public class EulerMathLibrary {

    /**
     * Melakukan satu langkah Metode Euler Eksplisit (Forward Euler).
     * RUMUS MATEMATIS: y_{n+1} = y_n + h * f(x_n, y_n)
     */
    public static double eulerExplicitStep(DoubleBinaryOperator f, double x, double y, double h) {
        if (h <= 0.0) {
            throw new IllegalArgumentException("Ukuran langkah h harus positif (> 0).");
        }
        return y + h * f.applyAsDouble(x, y);
    }

    /**
     * Melakukan satu langkah Metode Euler Implisit (Backward Euler) via Newton-Raphson.
     * RUMUS MATEMATIS:
     *   g(u) = u - y_n - h * f(x_{n+1}, u) = 0
     *   u_{k+1} = u_k - g(u_k) / (1 - h * df/dy(x_{n+1}, u_k))
     */
    public static double eulerBackwardStep(
        DoubleBinaryOperator f, double x, double y, double h, int maxIter, double tol
    ) {
        if (h <= 0.0) {
            throw new IllegalArgumentException("Ukuran langkah h harus positif (> 0).");
        }
        double xNext = x + h;
        double yNext = y + h * f.applyAsDouble(x, y);
        double eps = 1e-6;
        for (int k = 0; k < maxIter; k++) {
            double g = yNext - y - h * f.applyAsDouble(xNext, yNext);
            if (Math.abs(g) < tol) {
                break;
            }
            double dfDy = (f.applyAsDouble(xNext, yNext + eps) - f.applyAsDouble(xNext, yNext - eps)) / (2.0 * eps);
            double dg = 1.0 - h * dfDy;
            if (Math.abs(dg) < 1e-12) {
                break;
            }
            yNext -= g / dg;
        }
        return yNext;
    }

    /**
     * Melakukan satu langkah Metode Euler Termodifikasi (pembanding ringan orde 2;
     * detail metode prediktor-korektor dibahas di folder 3_Heun Method).
     * RUMUS MATEMATIS: y_{n+1} = y_n + 0.5 * h * (f(x_n, y_n) + f(x_n + h, y_n + h*k1))
     */
    public static double eulerModifiedStep(DoubleBinaryOperator f, double x, double y, double h) {
        if (h <= 0.0) {
            throw new IllegalArgumentException("Ukuran langkah h harus positif (> 0).");
        }
        double k1 = f.applyAsDouble(x, y);
        double k2 = f.applyAsDouble(x + h, y + h * k1);
        return y + 0.5 * h * (k1 + k2);
    }

    /**
     * Menyelesaikan PDB skalar dy/dx = f(x, y) dengan pilihan metode "explicit", "backward", atau "modified".
     */
    public static double[] solveEuler(
        DoubleBinaryOperator f, double x0, double y0, double xEnd, double h, String method
    ) {
        if (h <= 0.0) {
            throw new IllegalArgumentException("Ukuran langkah h harus positif (> 0).");
        }
        if (xEnd <= x0) {
            throw new IllegalArgumentException("xEnd harus lebih besar dari x0.");
        }
        int nSteps = Math.max(1, (int) Math.ceil((xEnd - x0) / h - 1e-12));
        double[] ys = new double[nSteps + 1];
        ys[0] = y0;
        double x = x0;
        double y = y0;
        String m = method.toLowerCase(Locale.US);

        for (int i = 0; i < nSteps; i++) {
            double hc = Math.min(h, xEnd - x);
            switch (m) {
                case "explicit":
                    y = eulerExplicitStep(f, x, y, hc);
                    break;
                case "backward":
                    y = eulerBackwardStep(f, x, y, hc, 30, 1e-10);
                    break;
                case "modified":
                    y = eulerModifiedStep(f, x, y, hc);
                    break;
                default:
                    throw new IllegalArgumentException("Metode tidak dikenal: " + method);
            }
            x += hc;
            ys[i + 1] = y;
        }
        return ys;
    }

    /** Overloading kompatibilitas boolean modified untuk solveEuler. */
    public static double[] solveEuler(
        DoubleBinaryOperator f, double x0, double y0, double xEnd, double h, boolean modified
    ) {
        return solveEuler(f, x0, y0, xEnd, h, modified ? "modified" : "explicit");
    }

    /**
     * Menyelesaikan sistem PDB vektor dy/dx = fSys(x, y) memakai Euler Eksplisit / Modified.
     * RUMUS MATEMATIS: y_{n+1} = y_n + h * f(x_n, y_n)
     */
    public static double[][] solveSystemEuler(
        BiFunction<Double, double[], double[]> fSys,
        double x0, double[] y0, double xEnd, double h, boolean modified
    ) {
        if (h <= 0.0 || xEnd <= x0 || y0 == null || y0.length == 0) {
            throw new IllegalArgumentException("Parameter sistem PDB tidak valid.");
        }
        int nSteps = Math.max(1, (int) Math.ceil((xEnd - x0) / h - 1e-12));
        int dim = y0.length;
        double[][] ys = new double[nSteps + 1][dim];
        double[] y = y0.clone();
        ys[0] = y.clone();
        double x = x0;

        for (int step = 0; step < nSteps; step++) {
            double hc = Math.min(h, xEnd - x);
            double[] k1 = fSys.apply(x, y);
            double[] yNext = new double[dim];
            if (modified) {
                double[] yPred = new double[dim];
                for (int j = 0; j < dim; j++) {
                    yPred[j] = y[j] + hc * k1[j];
                }
                double[] k2 = fSys.apply(x + hc, yPred);
                for (int j = 0; j < dim; j++) {
                    yNext[j] = y[j] + 0.5 * hc * (k1[j] + k2[j]);
                }
            } else {
                for (int j = 0; j < dim; j++) {
                    yNext[j] = y[j] + hc * k1[j];
                }
            }
            y = yNext;
            x += hc;
            ys[step + 1] = y.clone();
        }
        return ys;
    }

    /**
     * Mengestimasi orde konvergensi empiris p dari regresi linear log-log (ln h vs ln error).
     * RUMUS MATEMATIS: ln E(h) ≈ ln C + p * ln(h)
     */
    public static double estimateConvergenceOrder(double[] hs, double[] errors) {
        int n = hs.length;
        double[] lx = new double[n];
        double[] ly = new double[n];
        double mx = 0.0;
        double my = 0.0;
        for (int i = 0; i < n; i++) {
            lx[i] = Math.log(hs[i]);
            ly[i] = Math.log(errors[i]);
            mx += lx[i];
            my += ly[i];
        }
        mx /= n;
        my /= n;
        double num = 0.0;
        double den = 0.0;
        for (int i = 0; i < n; i++) {
            num += (lx[i] - mx) * (ly[i] - my);
            den += (lx[i] - mx) * (lx[i] - mx);
        }
        return num / den;
    }

    /** Menjalankan self-test ketat untuk memverifikasi akurasi, orde, dan stabilitas. */
    public static void main(String[] args) {
        double exact = Math.exp(-1.0);
        double[] expRes = solveEuler((x, y) -> -y, 0.0, 1.0, 1.0, 0.01, "explicit");
        double[] bckRes = solveEuler((x, y) -> -y, 0.0, 1.0, 1.0, 0.01, "backward");
        double errExp = Math.abs(expRes[expRes.length - 1] - exact);
        double errBck = Math.abs(bckRes[bckRes.length - 1] - exact);
        if (!(errExp < 5e-3 && errBck < 5e-3)) {
            throw new AssertionError("Galat Euler terlalu besar.");
        }

        // Uji orde konvergensi empiris p ≈ 1.0
        double[] hs = {0.2, 0.1, 0.05, 0.025};
        double[] errsExp = new double[hs.length];
        for (int i = 0; i < hs.length; i++) {
            double[] r = solveEuler((x, y) -> -y, 0.0, 1.0, 1.0, hs[i], "explicit");
            errsExp[i] = Math.abs(r[r.length - 1] - exact);
        }
        double orderExp = estimateConvergenceOrder(hs, errsExp);
        if (!(orderExp > 0.88 && orderExp < 1.12)) {
            throw new AssertionError("Orde konvergensi Explicit Euler tidak mendekati 1.0.");
        }

        // Uji stabilitas A-stable Backward Euler pada persamaan stiff dy/dx = -20y, h = 0.2
        double[] stiffExp = solveEuler((x, y) -> -20.0 * y, 0.0, 1.0, 2.0, 0.2, "explicit");
        double[] stiffBck = solveEuler((x, y) -> -20.0 * y, 0.0, 1.0, 2.0, 0.2, "backward");
        if (!(Math.abs(stiffExp[stiffExp.length - 1]) > 100.0 && stiffBck[stiffBck.length - 1] < 1e-4)) {
            throw new AssertionError("Pengujian stabilitas persamaan stiff gagal.");
        }

        // Uji sistem PDB 2D osilator harmonik y'' + y = 0 pada [0, pi]
        double[][] osc = solveSystemEuler(
            (t, s) -> new double[]{s[1], -s[0]}, 0.0, new double[]{1.0, 0.0}, Math.PI, 0.01, true
        );
        if (Math.abs(osc[osc.length - 1][0] - (-1.0)) > 1e-2) {
            throw new AssertionError("Solusi sistem osilator harmonik tidak akurat.");
        }

        System.out.printf(
            Locale.US,
            "[PASS] Java Euler Math Library | ExpErr=%.2e | BckErr=%.2e | pExp=%.2f | StiffBck=%.2e%n",
            errExp, errBck, orderExp, stiffBck[stiffBck.length - 1]
        );
    }
}
