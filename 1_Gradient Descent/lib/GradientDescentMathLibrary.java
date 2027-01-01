/**
 * LIBRARY - (Gradient Descent) Math Library.java
 * Pustaka matematis mandiri Regresi Linear, Normalisasi Z-Score, dan Optimasi Gradient Descent (Java).
 *
 * RUMUS MATEMATIS:
 * - Konversi harga emas : Harga_{Rp/g} = (Harga_{USD/oz} * Kurs) / 31.1035
 * - Normalisasi Z-Score : x_norm = (x - mean) / std
 * - Regresi Linear      : y_hat = w * x + b
 * - MSE                 : MSE = (1 / n) * sum((y_i - y_hat_i)^2)
 * - Gradien MSE         : dMSE/dw = (2/n) * sum((y_hat_i - y_i)*x_i), dMSE/db = (2/n) * sum(y_hat_i - y_i)
 */

import java.util.Locale;

public class GradientDescentMathLibrary {

    private static final double TROY_OUNCE_GRAMS = 31.1035;

    /** Mengonversi harga USD/oz ke Rupiah per gram. */
    public static double usdOzToIdrGram(double priceUsdOz, double usdIdrRate) {
        if (priceUsdOz < 0.0 || usdIdrRate <= 0.0) {
            throw new IllegalArgumentException("Harga dan kurs harus valid.");
        }
        return (priceUsdOz * usdIdrRate) / TROY_OUNCE_GRAMS;
    }

    /** Menghitung rata-rata aritmetika array. */
    public static double computeMean(double[] values) {
        if (values == null || values.length == 0) {
            throw new IllegalArgumentException("Array tidak boleh kosong.");
        }
        double sum = 0.0;
        for (double v : values) sum += v;
        return sum / values.length;
    }

    /** Menghitung standar deviasi populasi array. */
    public static double computeStd(double[] values) {
        double mean = computeMean(values);
        double sqSum = 0.0;
        for (double v : values) {
            double d = v - mean;
            sqSum += d * d;
        }
        return Math.sqrt(sqSum / values.length);
    }

    /** Menerapkan normalisasi Z-score: (x - mean) / std. */
    public static double[] zscoreTransform(double[] values, double mean, double std) {
        if (std <= 1e-15) throw new IllegalArgumentException("Standar deviasi harus positif.");
        double[] out = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            out[i] = (values[i] - mean) / std;
        }
        return out;
    }

    /** Mengembalikan array ternormalisasi ke skala asli: x_norm * std + mean. */
    public static double[] zscoreInverse(double[] valuesNorm, double mean, double std) {
        double[] out = new double[valuesNorm.length];
        for (int i = 0; i < valuesNorm.length; i++) {
            out[i] = valuesNorm[i] * std + mean;
        }
        return out;
    }

    /** Menghitung prediksi regresi linear y_hat = w * x + b. */
    public static double[] predictLinear(double[] xVals, double w, double b) {
        double[] out = new double[xVals.length];
        for (int i = 0; i < xVals.length; i++) {
            out[i] = w * xVals[i] + b;
        }
        return out;
    }

    /** Menghitung Mean Squared Error (MSE). */
    public static double meanSquaredError(double[] yTrue, double[] yPred) {
        double sse = 0.0;
        for (int i = 0; i < yTrue.length; i++) {
            double d = yTrue[i] - yPred[i];
            sse += d * d;
        }
        return sse / yTrue.length;
    }

    /** Menghitung koefisien determinasi R^2. */
    public static double r2Score(double[] yTrue, double[] yPred) {
        double meanY = computeMean(yTrue);
        double sse = 0.0, sst = 0.0;
        for (int i = 0; i < yTrue.length; i++) {
            double err = yTrue[i] - yPred[i];
            double dev = yTrue[i] - meanY;
            sse += err * err;
            sst += dev * dev;
        }
        return (sst <= 1e-15) ? 1.0 : 1.0 - (sse / sst);
    }

    /** Melatih regresi linear dengan Batch Gradient Descent; mengembalikan {w, b, initialLoss, finalLoss}. */
    public static double[] trainLinearRegressionGD(double[] xVals, double[] yVals, double lr, int epochs) {
        int n = xVals.length;
        double w = 0.0, b = 0.0;
        double initialLoss = 0.0, finalLoss = 0.0;

        for (int ep = 0; ep < epochs; ep++) {
            double[] yPred = predictLinear(xVals, w, b);
            double lossBefore = meanSquaredError(yVals, yPred);
            if (ep == 0) initialLoss = lossBefore;

            double dw = 0.0, db = 0.0;
            for (int i = 0; i < n; i++) {
                double err = yPred[i] - yVals[i];
                dw += err * xVals[i];
                db += err;
            }
            dw *= (2.0 / n);
            db *= (2.0 / n);

            w -= lr * dw;
            b -= lr * db;
            finalLoss = meanSquaredError(yVals, predictLinear(xVals, w, b));
        }
        return new double[] { w, b, initialLoss, finalLoss };
    }

    /** Pengujian otomatis fungsi konversi, Z-score, Regresi Linear GD, MSE, dan R^2. */
    public static void main(String[] args) {
        double rp = usdOzToIdrGram(2447.67, 15975.54);
        if (Math.abs(rp - 1257185.0) > 1.0) throw new AssertionError("Konversi USD->IDR gagal.");

        double[] xRaw = {0, 3, 4, 5, 6, 7};
        double[] yRaw = {1257185, 1284573, 1287012, 1291932, 1316541, 1316186};
        double mx = computeMean(xRaw), sx = computeStd(xRaw);
        double my = computeMean(yRaw), sy = computeStd(yRaw);
        double[] xNorm = zscoreTransform(xRaw, mx, sx);
        double[] yNorm = zscoreTransform(yRaw, my, sy);

        double[] res = trainLinearRegressionGD(xNorm, yNorm, 0.05, 500);
        double w = res[0], b = res[1];
        double[] predIdr = zscoreInverse(predictLinear(xNorm, w, b), my, sy);
        double r2 = r2Score(yRaw, predIdr);
        double mse = meanSquaredError(yRaw, predIdr);

        if (!(res[3] < res[2] && r2 > 0.85)) throw new AssertionError("Model GD gagal konvergen.");
        System.out.printf(
            Locale.US,
            "[PASS] Java Gradient Descent Math Library | w=%.6f | R2=%.4f | MSE=%.2f%n",
            w, r2, mse
        );
    }
}
