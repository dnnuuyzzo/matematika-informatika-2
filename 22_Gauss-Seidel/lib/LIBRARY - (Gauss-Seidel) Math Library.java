public class GaussSeidelMathLibrary {
    public static double[] solveGaussSeidel(double[][] A, double[] b, double tol, int maxIter) {
        int n = b.length;
        double[] x = new double[n];
        for (int it = 0; it < maxIter; it++) {
            double maxDiff = 0.0;
            for (int i = 0; i < n; i++) {
                double s = 0.0;
                for (int j = 0; j < n; j++) if (j != i) s += A[i][j] * x[j];
                double val = (b[i] - s) / A[i][i];
                maxDiff = Math.max(maxDiff, Math.abs(val - x[i]));
                x[i] = val;
            }
            if (maxDiff < tol) break;
        }
        return x;
    }

    public static void main(String[] args) {
        double[][] A = {{4, -1, 1}, {-1, 3, -1}, {1, -1, 2}};
        double[] b = {10, 15, 10};
        double[] x = solveGaussSeidel(A, b, 1e-8, 100);
        if (Math.abs(x[0] - 45.0 / 17.0) > 1e-5) throw new AssertionError("Gauss-Seidel mismatch");
        System.out.printf("[PASS] Java Gauss-Seidel Math Library | x=[%.4f, %.4f, %.4f]%n", x[0], x[1], x[2]);
    }
}
