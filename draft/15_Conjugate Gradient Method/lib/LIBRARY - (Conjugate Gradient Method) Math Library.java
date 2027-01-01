public class ConjugateGradientMathLibrary {
    private static double dot(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) s += a[i] * b[i];
        return s;
    }

    private static double[] matvec(double[][] A, double[] x) {
        double[] y = new double[A.length];
        for (int i = 0; i < A.length; i++) y[i] = dot(A[i], x);
        return y;
    }

    public static double[] linearCG(double[][] A, double[] b, double tol) {
        int n = b.length;
        double[] x = new double[n];
        double[] r = b.clone();
        double[] p = r.clone();
        double rsOld = dot(r, r);
        for (int k = 0; k < n * 2; k++) {
            if (Math.sqrt(rsOld) < tol) break;
            double[] ap = matvec(A, p);
            double alpha = rsOld / dot(p, ap);
            for (int i = 0; i < n; i++) { x[i] += alpha * p[i]; r[i] -= alpha * ap[i]; }
            double rsNew = dot(r, r);
            if (Math.sqrt(rsNew) < tol) break;
            double beta = rsNew / rsOld;
            for (int i = 0; i < n; i++) p[i] = r[i] + beta * p[i];
            rsOld = rsNew;
        }
        return x;
    }

    public static void main(String[] args) {
        double[][] A = {{4, 1}, {1, 3}};
        double[] b = {1, 2};
        double[] x = linearCG(A, b, 1e-12);
        if (Math.abs(x[0] - 1.0 / 11.0) > 1e-9 || Math.abs(x[1] - 7.0 / 11.0) > 1e-9) {
            throw new AssertionError("CG solution mismatch");
        }
        System.out.printf("[PASS] Java Conjugate Gradient Math Library | x=[%.4f, %.4f]%n", x[0], x[1]);
    }
}
