public class GaussEliminationMathLibrary {
    public static double[] solveGauss(double[][] A, double[] b, double tol) {
        int n = b.length;
        double[][] M = new double[n][n + 1];
        for (int i = 0; i < n; i++) {
            System.arraycopy(A[i], 0, M[i], 0, n);
            M[i][n] = b[i];
        }
        for (int i = 0; i < n; i++) {
            int piv = i;
            for (int r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
            if (Math.abs(M[piv][i]) < tol) throw new IllegalStateException("Singular matrix");
            double[] tmp = M[i]; M[i] = M[piv]; M[piv] = tmp;
            for (int r = i + 1; r < n; r++) {
                double factor = M[r][i] / M[i][i];
                for (int c = i; c <= n; c++) M[r][c] -= factor * M[i][c];
            }
        }
        double[] x = new double[n];
        for (int i = n - 1; i >= 0; i--) {
            double s = 0.0;
            for (int j = i + 1; j < n; j++) s += M[i][j] * x[j];
            x[i] = (M[i][n] - s) / M[i][i];
        }
        return x;
    }

    public static double maxResidual(double[][] A, double[] b, double[] x) {
        double maxR = 0.0;
        for (int i = 0; i < A.length; i++) {
            double ax = 0.0;
            for (int j = 0; j < x.length; j++) ax += A[i][j] * x[j];
            maxR = Math.max(maxR, Math.abs(ax - b[i]));
        }
        return maxR;
    }

    public static void main(String[] args) {
        double[][] A = {{1, 1, 1}, {2, 3, 1}, {1, 2, 3}};
        double[] b = {6, 14, 14};
        double[] x = solveGauss(A, b, 1e-12);
        double res = maxResidual(A, b, x);
        if (res > 1e-10) throw new AssertionError("Gauss residual too large");
        System.out.printf("[PASS] Java Eliminasi Gauss Math Library | x=[%.2f, %.2f, %.2f], res=%.2e%n", x[0], x[1], x[2], res);
    }
}
