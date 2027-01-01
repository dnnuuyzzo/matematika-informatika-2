/**
 * LIBRARY - (Newton-Raphson Method) Math Library.java
 * Pustaka matematis mandiri Metode Newton-Raphson dan Analisis Suku Bunga Kredit (Java).
 *
 * RUMUS MATEMATIS:
 * - Iterasi Newton-Raphson : x_{k+1} = x_k - f(x_k) / f'(x_k)
 * - Fungsi Anuitas Kredit  : f(j)  = 1 - (1 + j)^(-n) - (PV / C) * j = 0
 * - Turunan Pertama        : f'(j) = n * (1 + j)^(-n - 1) - (PV / C)
 * - Bunga Efektif Tahunan  : i     = (1 + j)^12 - 1
 */

import java.util.Locale;
import java.util.function.DoubleUnaryOperator;

public class NewtonRaphsonMathLibrary {

    /** Menghitung nilai fungsi anuitas f(j) = 1 - (1 + j)^(-n) - (PV / C) * j. */
    public static double annuityFunction(double j, double pv, double payment, int nMonths) {
        return 1.0 - Math.pow(1.0 + j, -nMonths) - (pv / payment) * j;
    }

    /** Menghitung turunan pertama f'(j) = n * (1 + j)^(-n - 1) - (PV / C). */
    public static double annuityDerivative(double j, double pv, double payment, int nMonths) {
        return nMonths * Math.pow(1.0 + j, -nMonths - 1) - (pv / payment);
    }

    /** Mengonversi bunga bulanan j ke bunga efektif tahunan i = (1 + j)^12 - 1. */
    public static double effectiveAnnualRate(double jMonthly) {
        return Math.pow(1.0 + jMonthly, 12) - 1.0;
    }

    /** Mencari akar persamaan f(x) = 0 menggunakan metode Newton-Raphson. */
    public static double newtonRaphsonRoot(
            DoubleUnaryOperator f,
            DoubleUnaryOperator df,
            double x0,
            double tol,
            int maxIter) {
        double x = x0;
        for (int k = 0; k < maxIter; k++) {
            double fx = f.applyAsDouble(x);
            double dfx = df.applyAsDouble(x);
            if (Math.abs(dfx) < 1e-14) {
                throw new ArithmeticException("Turunan mendekati nol.");
            }
            double xNext = x - fx / dfx;
            if (Math.abs(xNext - x) < tol) {
                return xNext;
            }
            x = xNext;
        }
        throw new IllegalStateException("Newton-Raphson tidak konvergen.");
    }

    /** Pengujian otomatis akar polinomial dan suku bunga kredit 12, 24, dan 36 bulan. */
    public static void main(String[] args) {
        double sqrt2 = newtonRaphsonRoot(x -> x * x - 2.0, x -> 2.0 * x, 1.5, 1e-12, 50);
        if (Math.abs(sqrt2 - Math.sqrt(2.0)) > 1e-11) {
            throw new AssertionError("Akar sqrt(2) tidak tepat.");
        }

        double pv = 17_930_000.0;
        double j12 = newtonRaphsonRoot(
            j -> annuityFunction(j, pv, 2_007_000.0, 12),
            j -> annuityDerivative(j, pv, 2_007_000.0, 12),
            0.049895, 1e-6, 50
        );
        double j24 = newtonRaphsonRoot(
            j -> annuityFunction(j, pv, 1_411_000.0, 24),
            j -> annuityDerivative(j, pv, 1_411_000.0, 24),
            0.056630, 1e-6, 50
        );
        double j36 = newtonRaphsonRoot(
            j -> annuityFunction(j, pv, 930_000.0, 36),
            j -> annuityDerivative(j, pv, 930_000.0, 36),
            0.036990, 1e-6, 50
        );

        if (Math.abs(j12 - 0.048598) > 1e-4 || Math.abs(j24 - 0.058650) > 1e-4 || Math.abs(j36 - 0.038600) > 1e-4) {
            throw new AssertionError("Estimasi bunga kredit tidak sesuai.");
        }

        System.out.printf(
            Locale.US,
            "[PASS] Java Newton-Raphson Math Library | j12=%.4f%% (i=%.2f%%) | j24=%.4f%% (i=%.2f%%) | j36=%.4f%% (i=%.2f%%)%n",
            j12 * 100.0, effectiveAnnualRate(j12) * 100.0,
            j24 * 100.0, effectiveAnnualRate(j24) * 100.0,
            j36 * 100.0, effectiveAnnualRate(j36) * 100.0
        );
    }
}
