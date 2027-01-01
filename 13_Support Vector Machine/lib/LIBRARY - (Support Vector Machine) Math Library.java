public class SvmMathLibrary {
    public static double rbfKernel(double[] a, double[] b, double gamma) {
        double sq = 0.0;
        for (int i = 0; i < a.length; i++) sq += Math.pow(a[i] - b[i], 2);
        return Math.exp(-gamma * sq);
    }

    public static double[] trainRbfSvm(double[][] X, int[] y, double C, double gamma, double lr, int epochs) {
        int n = X.length;
        double[] alpha = new double[n];
        double b = 0.0, reg = 1.0 / (C * n);
        double[][] K = new double[n][n];
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) K[i][j] = rbfKernel(X[i], X[j], gamma);
        for (int ep = 0; ep < epochs; ep++) {
            double[] scores = new double[n];
            for (int i = 0; i < n; i++) {
                double s = b;
                for (int j = 0; j < n; j++) s += K[i][j] * alpha[j];
                scores[i] = s;
            }
            for (int i = 0; i < n; i++) {
                double viol = y[i] * scores[i] < 1.0 ? 1.0 : 0.0;
                double gradB = -viol * y[i] / n;
                double gradA = 0.0;
                for (int j = 0; j < n; j++) {
                    double vj = y[j] * scores[j] < 1.0 ? 1.0 : 0.0;
                    gradA += -K[j][i] * vj * y[j] / n + reg * K[i][j] * alpha[j];
                }
                alpha[i] -= lr * gradA;
                b -= lr * gradB;
            }
        }
        double[] out = new double[n + 1];
        System.arraycopy(alpha, 0, out, 0, n);
        out[n] = b;
        return out;
    }

    public static int predict(double[][] X, double[] model, double[] pt, double gamma) {
        double score = model[X.length];
        for (int j = 0; j < X.length; j++) score += rbfKernel(pt, X[j], gamma) * model[j];
        return score >= 0.0 ? 1 : -1;
    }

    public static void main(String[] args) {
        double[][] X = {{-2, -2}, {-1.5, -1}, {2, 2}, {1.5, 2.5}};
        int[] y = {1, 1, -1, -1};
        double[] model = trainRbfSvm(X, y, 1.0, 0.5, 0.05, 200);
        if (predict(X, model, new double[]{-1.8, -1.5}, 0.5) != 1 || predict(X, model, new double[]{1.8, 2.2}, 0.5) != -1) {
            throw new AssertionError("SVM classification mismatch");
        }
        System.out.println("[PASS] Java Support Vector Machine Math Library | Classification passed");
    }
}
