/**
 * Pustaka Matematika Inti untuk Optimisasi Gradient Descent (Java).
 *
 * Menyediakan operasi dot product, fungsi sigmoid beserta turunannya, fungsi biaya
 * Binary Cross-Entropy (+ L2) dan MSE, pembaruan Batch GD, Momentum, Adam, serta
 * optimisasi fungsi skalar 1D dilengkapi self-test ketat di metode main.
 *
 * RUMUS MATEMATIS UTAMA:
 * - Dot product          : a . b = sum(a_i * b_i)
 * - Sigmoid              : sigma(z) = 1 / (1 + exp(-z)), sigma'(z) = sigma(z)(1 - sigma(z))
 * - Binary Cross-Entropy : J(w, b) = -(1/m) * sum[y_i ln(p_i) + (1-y_i) ln(1-p_i)]
 *                                    + (lambda / (2m)) * ||w||_2^2
 * - Gradien Logistik     : nabla_w J = (1/m) * X^T (y_hat - y) + (lambda / m) * w
 *                          dJ/db     = (1/m) * sum(y_hat_i - y_i)
 * - Momentum             : v_t = beta * v_{t-1} + (1 - beta) * g_t
 * - Adam                 : m_hat_t = m_t / (1 - beta1^t), v_hat_t = v_t / (1 - beta2^t)
 */

import java.util.Locale;
import java.util.function.DoubleUnaryOperator;

public class GradientDescentMathLibrary {

    /**
     * Menghitung hasil kali titik (dot product) dua vektor berdimensi sama.
     * RUMUS MATEMATIS: a . b = sum_{i=0}^{n-1} a_i * b_i
     */
    public static double dot(double[] a, double[] b) {
        if (a == null || b == null || a.length != b.length) {
            throw new IllegalArgumentException("Panjang vektor a dan b harus sama dan tidak null.");
        }
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    /**
     * Menghitung fungsi aktivasi sigmoid dengan proteksi overflow eksponensial.
     * RUMUS MATEMATIS: sigma(z) = 1 / (1 + e^(-z))
     */
    public static double sigmoid(double z) {
        double zc = Math.max(-500.0, Math.min(500.0, z));
        return 1.0 / (1.0 + Math.exp(-zc));
    }

    /**
     * Menghitung turunan pertama fungsi aktivasi sigmoid.
     * RUMUS MATEMATIS: sigma'(z) = sigma(z) * (1 - sigma(z))
     */
    public static double sigmoidDerivative(double z) {
        double s = sigmoid(z);
        return s * (1.0 - s);
    }

    /**
     * Menghitung Binary Cross-Entropy (Log Loss) dengan regularisasi L2 opsional.
     * RUMUS MATEMATIS:
     *   J(w, b) = -(1/m) * sum[y_i ln(p_i) + (1-y_i) ln(1-p_i)] + (lambda / (2m)) * ||w||_2^2
     */
    public static double binaryCrossEntropy(int[] yTrue, double[] yPred, double lambdaL2, double[] weights) {
        if (yTrue.length == 0 || yTrue.length != yPred.length) {
            throw new IllegalArgumentException("yTrue dan yPred harus tidak kosong dan panjangnya sama.");
        }
        double eps = 1e-15;
        double total = 0.0;
        for (int i = 0; i < yTrue.length; i++) {
            double p = Math.max(eps, Math.min(1.0 - eps, yPred[i]));
            total += yTrue[i] * Math.log(p) + (1 - yTrue[i]) * Math.log(1.0 - p);
        }
        double loss = -total / yTrue.length;
        if (lambdaL2 > 0.0 && weights != null) {
            loss += (lambdaL2 / (2.0 * yTrue.length)) * dot(weights, weights);
        }
        return loss;
    }

    /** Overloading Binary Cross-Entropy tanpa regularisasi L2. */
    public static double binaryCrossEntropy(int[] yTrue, double[] yPred) {
        return binaryCrossEntropy(yTrue, yPred, 0.0, null);
    }

    /**
     * Menghitung Mean Squared Error (MSE) antara target aktual dan prediksi.
     * RUMUS MATEMATIS: J_MSE = (1/m) * sum[(y_hat_i - y_i)^2]
     */
    public static double meanSquaredError(double[] yTrue, double[] yPred) {
        if (yTrue.length == 0 || yTrue.length != yPred.length) {
            throw new IllegalArgumentException("yTrue dan yPred harus tidak kosong dan panjangnya sama.");
        }
        double sumSq = 0.0;
        for (int i = 0; i < yTrue.length; i++) {
            double diff = yPred[i] - yTrue[i];
            sumSq += diff * diff;
        }
        return sumSq / yTrue.length;
    }

    /**
     * Melakukan satu iterasi Batch Gradient Descent pada Logistic Regression.
     * RUMUS MATEMATIS:
     *   nabla_w J = (1/m) * X^T (y_hat - y) + (lambda/m) * w
     *   dJ/db     = (1/m) * sum(y_hat_i - y_i)
     *   w_{t+1}   = w_t - alpha * nabla_w J,  b_{t+1} = b_t - alpha * dJ/db
     */
    public static double logisticStep(
        double[][] X, int[] y, double[] w, double[] biasRef, double lr, double lambdaL2
    ) {
        if (lr <= 0.0) {
            throw new IllegalArgumentException("Learning rate harus positif (> 0).");
        }
        int m = y.length;
        int n = X[0].length;
        double[] dW = new double[n];
        double[] yPred = new double[m];
        double db = 0.0;

        for (int i = 0; i < m; i++) {
            yPred[i] = sigmoid(dot(X[i], w) + biasRef[0]);
            double err = yPred[i] - y[i];
            db += err;
            for (int j = 0; j < n; j++) {
                dW[j] += err * X[i][j];
            }
        }

        double currentLoss = binaryCrossEntropy(y, yPred, lambdaL2, w);
        for (int j = 0; j < n; j++) {
            double gradJ = (dW[j] / m) + (lambdaL2 / m) * w[j];
            w[j] -= lr * gradJ;
        }
        biasRef[0] -= lr * (db / m);
        return currentLoss;
    }

    /** Overloading logisticStep tanpa regularisasi L2. */
    public static double logisticStep(double[][] X, int[] y, double[] w, double[] biasRef, double lr) {
        return logisticStep(X, y, w, biasRef, lr, 0.0);
    }

    /**
     * Melakukan satu langkah pembaruan Momentum secara in-place pada vektor parameter dan kecepatan.
     * RUMUS MATEMATIS:
     *   v_t     = beta * v_{t-1} + (1 - beta) * g_t
     *   x_{t+1} = x_t - alpha * v_t
     */
    public static void momentumStep(double[] params, double[] grad, double[] velocity, double lr, double beta) {
        if (lr <= 0.0 || beta < 0.0 || beta >= 1.0) {
            throw new IllegalArgumentException("lr harus > 0 dan beta berada di [0, 1).");
        }
        for (int j = 0; j < params.length; j++) {
            velocity[j] = beta * velocity[j] + (1.0 - beta) * grad[j];
            params[j] -= lr * velocity[j];
        }
    }

    /**
     * Melakukan satu langkah pembaruan Adam secara in-place.
     * RUMUS MATEMATIS:
     *   m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
     *   v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
     *   x_{t+1} = x_t - alpha * (m_t / (1 - beta1^t)) / (sqrt(v_t / (1 - beta2^t)) + eps)
     */
    public static void adamStep(
        double[] params, double[] grad, double[] mVec, double[] vVec,
        int t, double lr, double beta1, double beta2, double eps
    ) {
        if (t < 1 || lr <= 0.0) {
            throw new IllegalArgumentException("t harus >= 1 dan lr > 0.");
        }
        double b1Corr = 1.0 - Math.pow(beta1, t);
        double b2Corr = 1.0 - Math.pow(beta2, t);
        for (int j = 0; j < params.length; j++) {
            mVec[j] = beta1 * mVec[j] + (1.0 - beta1) * grad[j];
            vVec[j] = beta2 * vVec[j] + (1.0 - beta2) * grad[j] * grad[j];
            double mHat = mVec[j] / b1Corr;
            double vHat = vVec[j] / b2Corr;
            params[j] -= lr * mHat / (Math.sqrt(vHat) + eps);
        }
    }

    /**
     * Meminimalkan fungsi skalar 1D f(x) dengan turunan df menggunakan Gradient Descent.
     * RUMUS MATEMATIS: x_{t+1} = x_t - alpha * f'(x_t)
     */
    public static double minimize1D(DoubleUnaryOperator df, double x0, double lr, int nIter) {
        if (lr <= 0.0 || nIter < 1) {
            throw new IllegalArgumentException("lr harus > 0 dan nIter >= 1.");
        }
        double x = x0;
        for (int i = 0; i < nIter; i++) {
            x -= lr * df.applyAsDouble(x);
        }
        return x;
    }

    /** Menjalankan self-test ketat untuk memverifikasi seluruh komponen pustaka. */
    public static void main(String[] args) {
        // 1. Uji dot product, sigmoid, dan turunan sigmoid
        if (Math.abs(dot(new double[]{1.0, 2.0, 3.0}, new double[]{4.0, 5.0, 6.0}) - 32.0) > 1e-12) {
            throw new AssertionError("Dot product tidak sesuai.");
        }
        if (Math.abs(sigmoid(0.0) - 0.5) > 1e-12 || Math.abs(sigmoidDerivative(0.0) - 0.25) > 1e-12) {
            throw new AssertionError("Sigmoid atau turunannya tidak sesuai.");
        }

        // 2. Uji konvergensi Logistic Regression
        double[][] X = {{1, 0}, {2, 0}, {0, 1}, {0, 2}};
        int[] y = {1, 1, 0, 0};
        double[] w = {0.0, 0.0};
        double[] b = {0.0};
        double firstLoss = 0.0;
        double lastLoss = 0.0;
        for (int step = 0; step < 300; step++) {
            double loss = logisticStep(X, y, w, b, 0.2, 0.0);
            if (step == 0) {
                firstLoss = loss;
            }
            lastLoss = loss;
        }
        if (!(lastLoss < firstLoss && lastLoss < 0.15)) {
            throw new AssertionError("Logistic Regression GD tidak konvergen.");
        }

        // 3. Uji optimisasi 1D f(x) = (x - 3)^2 + 2
        double xOpt = minimize1D(x -> 2.0 * (x - 3.0), -1.0, 0.2, 80);
        if (Math.abs(xOpt - 3.0) > 1e-6) {
            throw new AssertionError("minimize1D gagal menuju x* = 3.");
        }

        // 4. Uji Momentum dan Adam pada lembah elips 2D f(x, y) = x^2 + 10y^2
        double[] pMom = {4.0, 2.0};
        double[] vel = {0.0, 0.0};
        for (int i = 0; i < 120; i++) {
            double[] g = {2.0 * pMom[0], 20.0 * pMom[1]};
            momentumStep(pMom, g, vel, 0.08, 0.9);
        }
        double fMom = pMom[0] * pMom[0] + 10.0 * pMom[1] * pMom[1];
        if (fMom >= 1e-3) {
            throw new AssertionError("Momentum 2D gagal konvergen.");
        }

        double[] pAdam = {4.0, 2.0};
        double[] mVec = {0.0, 0.0};
        double[] vVec = {0.0, 0.0};
        for (int t = 1; t <= 250; t++) {
            double[] g = {2.0 * pAdam[0], 20.0 * pAdam[1]};
            adamStep(pAdam, g, mVec, vVec, t, 0.25, 0.9, 0.999, 1e-8);
        }
        double fAdam = pAdam[0] * pAdam[0] + 10.0 * pAdam[1] * pAdam[1];
        if (fAdam >= 1e-3) {
            throw new AssertionError("Adam 2D gagal konvergen.");
        }

        System.out.printf(
            Locale.US,
            "[PASS] Java Gradient Descent Math Library | Loss %.4f -> %.4f | 1D x*=%.6f | fMom=%.2e | fAdam=%.2e%n",
            firstLoss, lastLoss, xOpt, fMom, fAdam
        );
    }
}
