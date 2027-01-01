import java.util.Arrays;

public class NumericalDifferentiationMathLibrary {
    public static double[] diffForward(double[] data, double dt) {
        double[] res = new double[Math.max(0, data.length - 1)];
        for (int i = 0; i < res.length; i++) res[i] = (data[i + 1] - data[i]) / dt;
        return res;
    }

    public static double[] diffCentral(double[] data, double dt) {
        int n = data.length;
        if (n < 3) return diffForward(data, dt);
        double[] res = new double[n];
        res[0] = (data[1] - data[0]) / dt;
        for (int i = 1; i < n - 1; i++) res[i] = (data[i + 1] - data[i - 1]) / (2.0 * dt);
        res[n - 1] = (data[n - 1] - data[n - 2]) / dt;
        return res;
    }

    public static double[] diffSecondCentral(double[] data, double dt) {
        if (data.length < 3) return new double[0];
        double[] res = new double[data.length - 2];
        double dt2 = dt * dt;
        for (int i = 1; i < data.length - 1; i++) res[i - 1] = (data[i + 1] - 2.0 * data[i] + data[i - 1]) / dt2;
        return res;
    }

    public static void main(String[] args) {
        double[] y = {0, 1, 4, 9, 16};
        double[] df = diffForward(y, 1.0);
        double[] dc = diffCentral(y, 1.0);
        double[] d2 = diffSecondCentral(y, 1.0);
        if (!Arrays.equals(df, new double[]{1, 3, 5, 7}) || dc[2] != 4.0 || d2[0] != 2.0) {
            throw new AssertionError("Finite difference check failed");
        }
        System.out.printf("[PASS] Java Numerical Differentiation Math Library | f'(2)=%.1f, f''=%.1f%n", dc[2], d2[0]);
    }
}
