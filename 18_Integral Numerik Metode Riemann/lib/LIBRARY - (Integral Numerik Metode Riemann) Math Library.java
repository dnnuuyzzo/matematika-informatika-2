import java.util.function.DoubleUnaryOperator;

public class RiemannMathLibrary {
    public static double riemannLeft(DoubleUnaryOperator f, double a, double b, int n) {
        double h = (b - a) / n, total = 0.0;
        for (int i = 0; i < n; i++) total += f.applyAsDouble(a + i * h);
        return total * h;
    }

    public static double riemannRight(DoubleUnaryOperator f, double a, double b, int n) {
        double h = (b - a) / n, total = 0.0;
        for (int i = 1; i <= n; i++) total += f.applyAsDouble(a + i * h);
        return total * h;
    }

    public static double riemannMidpoint(DoubleUnaryOperator f, double a, double b, int n) {
        double h = (b - a) / n, total = 0.0;
        for (int i = 0; i < n; i++) total += f.applyAsDouble(a + (i + 0.5) * h);
        return total * h;
    }

    public static void main(String[] args) {
        double mid = riemannMidpoint(x -> x * x, 0.0, 1.0, 500);
        if (Math.abs(mid - 1.0 / 3.0) > 1e-5) throw new AssertionError("Riemann midpoint error");
        System.out.printf("[PASS] Java Integral Riemann Math Library | midpoint=%.6f%n", mid);
    }
}
