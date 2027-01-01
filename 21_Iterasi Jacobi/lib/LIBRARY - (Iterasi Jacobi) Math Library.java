public class JacobiMathLibrary {
    public static boolean isDiagonallyDominant(double[][] A) {
        for (int i = 0; i < A.length; i++) {
            double diag = Math.abs(A[i][i]), off = 0.0;
            for (int j = 0; j < A[i].length; j++) if (j != i) off += Math.abs(A[i][j]);
            if (diag <= off) return false;
        }
        return true;
    }

    public static double[] solveJacobi(double[][] A, double[] b, double tol, int maxIter) {
        int n = b.length;
        double[] x = new double[n];
        for (int it = 0; it < maxIter; it++) {
            double[] xNew = new double[n];
            double errSq = 0.0;
            for (int i = 0; i < n; i++) {
                double s = 0.0;
                for (int j = 0; j < n; j++) if (j != i) s += A[i][j] * x[j];
                xNew[i] = (b[i] - s) / A[i][i];
                errSq += Math.pow(xNew[i] - x[i], 2);
            }
            x = xNew;
            if (Math.sqrt(errSq) < tol) break;
        }
        return x;
    }

    public static void main(String[] args) {
        double[][] A = {{4, 1}, {1, 3}};
        double[] b = {5, 5};
        if (!isDiagonallyDominant(A)) throw new AssertionError("Should be diagonally dominant");
        double[] x = solveJacobi(A, b, 1e-9, 200);
        if (Math.abs(x[0] - 10.0 / 11.0) > 1e-6 || Math.abs(x[1] - 15.0 / 11.0) > 1e-6) {
            throw new AssertionError("Jacobi solution mismatch");
        }
        System.out.printf("[PASS] Java Iterasi Jacobi Math Library | x=[%.4f, %.4f]%n", x[0], x[1]);
    }
}
