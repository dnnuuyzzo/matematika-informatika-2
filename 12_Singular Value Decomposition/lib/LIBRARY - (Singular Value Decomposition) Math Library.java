public class SvdMathLibrary {
    public static double[][] transpose(double[][] A) {
        int m = A.length, n = A[0].length;
        double[][] T = new double[n][m];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) T[j][i] = A[i][j];
        return T;
    }

    public static double[][] multiply(double[][] A, double[][] B) {
        int m = A.length, kLen = A[0].length, n = B[0].length;
        double[][] C = new double[m][n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < kLen; k++) C[i][j] += A[i][k] * B[k][j];
        return C;
    }

    public static double[] singularValues2xN(double[][] A) {
        double[][] AAT = multiply(A, transpose(A));
        double a = AAT[0][0], b = AAT[0][1], c = AAT[1][0], d = AAT[1][1];
        double tr = a + d;
        double disc = Math.sqrt(Math.max(0.0, tr * tr - 4.0 * (a * d - b * c)));
        return new double[]{Math.sqrt((tr + disc) / 2.0), Math.sqrt((tr - disc) / 2.0)};
    }

    public static void main(String[] args) {
        double[][] A = {{3.0, 1.0, 1.0}, {-1.0, 3.0, 1.0}};
        double[] s = singularValues2xN(A);
        if (Math.abs(s[0] - Math.sqrt(12.0)) > 1e-9 || Math.abs(s[1] - Math.sqrt(10.0)) > 1e-9) {
            throw new AssertionError("SVD 2x3 singular values mismatch");
        }
        System.out.printf("[PASS] Java SVD Math Library | s1=%.4f, s2=%.4f%n", s[0], s[1]);
    }
}
