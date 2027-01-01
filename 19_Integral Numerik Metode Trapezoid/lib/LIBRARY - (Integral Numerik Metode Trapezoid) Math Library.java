import java.util.function.DoubleUnaryOperator;

public class TrapezoidMathLibrary {
    public static double integrateIntervals(double[] x, double[] y) {
        double total = 0.0;
        for (int i = 0; i < x.length - 1; i++) total += 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]);
        return total;
    }

    public static double integrateFunction(DoubleUnaryOperator f, double a, double b, int n) {
        double h = (b - a) / n;
        double sum = 0.5 * (f.applyAsDouble(a) + f.applyAsDouble(b));
        for (int i = 1; i < n; i++) sum += f.applyAsDouble(a + i * h);
        return sum * h;
    }

    public static void main(String[] args) {
        double area = integrateFunction(x -> x * x, 0.0, 2.0, 1000);
        double daily = integrateIntervals(new double[]{0, 4, 8, 12, 16, 20, 24}, new double[]{0.8, 0.9, 1.0, 2.5, 0.6, 1.0, 0.8});
        if (Math.abs(area - 8.0 / 3.0) > 1e-4 || Math.abs(daily - 27.2) > 1e-9) {
            throw new AssertionError("Trapezoid verification failed");
        }
        System.out.printf("[PASS] Java Integral Trapezoid Math Library | f(x)=x^2->%.5f, harian=%.2f kWh%n", area, daily);
    }
}
