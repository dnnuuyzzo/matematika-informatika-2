public class PcaMathLibrary {
    public static double[][] covarianceMatrix(double[][] X) {
        int n = X.length, d = X[0].length;
        double[] means = new double[d];
        for (double[] row : X) for (int j = 0; j < d; j++) means[j] += row[j] / n;
        double[][] cov = new double[d][d];
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                double sum = 0.0;
                for (int r = 0; r < n; r++) sum += (X[r][i] - means[i]) * (X[r][j] - means[j]);
                cov[i][j] = cov[j][i] = sum / (n - 1);
            }
        }
        return cov;
    }

    public static double powerIterationMaxEigen(double[][] M, double[] outVec, int maxIter) {
        int n = M.length;
        for (int i = 0; i < n; i++) outVec[i] = 1.0 / Math.sqrt(n);
        double lambda = 0.0;
        for (int it = 0; it < maxIter; it++) {
            double[] mv = new double[n];
            double normSq = 0.0;
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) mv[i] += M[i][j] * outVec[j];
                normSq += mv[i] * mv[i];
            }
            double norm = Math.sqrt(normSq);
            for (int i = 0; i < n; i++) outVec[i] = mv[i] / norm;
            lambda = 0.0;
            for (int i = 0; i < n; i++) {
                double rowDot = 0.0;
                for (int j = 0; j < n; j++) rowDot += M[i][j] * outVec[j];
                lambda += outVec[i] * rowDot;
            }
        }
        return lambda;
    }

    public static void main(String[] args) {
        double[][] X = {{1, 2}, {2, 4}, {3, 6}, {4, 8}};
        double[][] cov = covarianceMatrix(X);
        double[] vec = new double[2];
        double lam = powerIterationMaxEigen(cov, vec, 200);
        if (Math.abs(lam - 25.0 / 3.0) > 1e-6 || Math.abs(Math.abs(vec[1] / vec[0]) - 2.0) > 1e-6) {
            throw new AssertionError("PCA eigenvalue mismatch");
        }
        System.out.printf("[PASS] Java PCA Math Library | lambda1=%.4f, ratio=%.2f%n", lam, vec[1] / vec[0]);
    }
}
