import java.util.function.DoubleUnaryOperator;

public class LimitMathLibrary {
    public static double numericLimit(DoubleUnaryOperator fn, double c, double tol) {
        double left = Double.NaN, right = Double.NaN;
        for (int i = 0; i < 6; i++) {
            double h = 0.1 / Math.pow(10.0, i);
            left = fn.applyAsDouble(c - h);
            right = fn.applyAsDouble(c + h);
        }
        if (!Double.isFinite(left) || !Double.isFinite(right)) return Double.NaN;
        return Math.abs(left - right) < tol ? (left + right) / 2.0 : Double.NaN;
    }

    public static double limitInfinity(DoubleUnaryOperator fn) {
        return fn.applyAsDouble(1e6);
    }

    public static double commercialLensPower(double focusMeters) {
        return Math.round((1.0 / focusMeters) * 4.0) / 4.0;
    }

    public static void main(String[] args) {
        double l1 = numericLimit(x -> (x * x - 4.0) / (x - 2.0), 2.0, 1e-4);
        double l2 = numericLimit(x -> Math.sin(x) / x, 0.0, 1e-4);
        double l3 = limitInfinity(x -> (3.0 * x * x + 5.0 * x - 2.0) / (2.0 * x * x - 7.0 * x + 3.0));
        if (Math.abs(l1 - 4.0) > 1e-4 || Math.abs(l2 - 1.0) > 1e-4 || Math.abs(l3 - 1.5) > 1e-4 || commercialLensPower(0.8) != 1.25) {
            throw new AssertionError("Limit check failed");
        }
        System.out.printf("[PASS] Java Limit Math Library | l1=%.4f, l2=%.4f, inf=%.4f%n", l1, l2, l3);
    }
}
