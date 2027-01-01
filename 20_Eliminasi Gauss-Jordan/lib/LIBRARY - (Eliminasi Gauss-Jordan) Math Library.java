public class GaussJordanMathLibrary {
    public static double[][] rref(double[][] A, double[] b, double tol) {
        int m = A.length, n = A[0].length;
        double[][] M = new double[m][n + 1];
        for (int i = 0; i < m; i++) {
            System.arraycopy(A[i], 0, M[i], 0, n);
            M[i][n] = b[i];
        }
        int r = 0;
        for (int c = 0; c < n && r < m; c++) {
            int piv = r;
            for (int i = r + 1; i < m; i++) if (Math.abs(M[i][c]) > Math.abs(M[piv][c])) piv = i;
            if (Math.abs(M[piv][c]) < tol) continue;
            double[] tmp = M[r]; M[r] = M[piv]; M[piv] = tmp;
            double pv = M[r][c];
            for (int j = 0; j <= n; j++) M[r][j] /= pv;
            for (int i = 0; i < m; i++) {
                if (i != r && Math.abs(M[i][c]) > tol) {
                    double f = M[i][c];
                    for (int j = 0; j <= n; j++) M[i][j] -= f * M[r][j];
                }
            }
            r++;
        }
        return M;
    }

    public static void main(String[] args) {
        double[][] A = {{2, 1, -1}, {-3, -1, 2}, {-2, 1, 2}};
        double[] b = {8, -11, -3};
        double[][] M = rref(A, b, 1e-12);
        double[] sol = {M[0][3], M[1][3], M[2][3]};
        if (Math.abs(sol[0] - 2.0) > 1e-9 || Math.abs(sol[1] - 3.0) > 1e-9 || Math.abs(sol[2] + 1.0) > 1e-9) {
            throw new AssertionError("Gauss-Jordan solution mismatch");
        }
        System.out.printf("[PASS] Java Eliminasi Gauss-Jordan Math Library | x=[%.2f, %.2f, %.2f]%n", sol[0], sol[1], sol[2]);
    }
}
