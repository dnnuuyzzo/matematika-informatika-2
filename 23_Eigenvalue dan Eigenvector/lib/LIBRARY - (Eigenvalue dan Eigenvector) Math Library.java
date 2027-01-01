public class EigenMathLibrary {
    public static double powerIteration(double[][] M, int maxIter, double tol) {
        int n = M.length;
        double[] b = new double[n];
        for (int i = 0; i < n; i++) b[i] = 1.0 / Math.sqrt(n);
        double lambdaPrev = 0.0;
        for (int it = 0; it < maxIter; it++) {
            double[] bNew = new double[n];
            double normSq = 0.0;
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) bNew[i] += M[i][j] * b[j];
                normSq += bNew[i] * bNew[i];
            }
            double norm = Math.sqrt(normSq);
            for (int i = 0; i < n; i++) b[i] = bNew[i] / norm;
            double lambdaCurr = 0.0;
            for (int i = 0; i < n; i++) {
                double rowSum = 0.0;
                for (int j = 0; j < n; j++) rowSum += M[i][j] * b[j];
                lambdaCurr += b[i] * rowSum;
            }
            if (Math.abs(lambdaCurr - lambdaPrev) < tol) return lambdaCurr;
            lambdaPrev = lambdaCurr;
        }
        return lambdaPrev;
    }

    public static void main(String[] args) {
        double lam = powerIteration(new double[][]{{2, 1}, {1, 2}}, 500, 1e-10);
        if (Math.abs(lam - 3.0) > 1e-6) throw new AssertionError("Eigenvalue mismatch");
        System.out.printf("[PASS] Java Eigenvalue & Eigenvector Math Library | lambda_max=%.6f%n", lam);
    }
}
