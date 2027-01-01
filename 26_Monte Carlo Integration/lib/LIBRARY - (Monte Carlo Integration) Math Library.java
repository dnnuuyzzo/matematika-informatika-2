import java.util.function.DoubleUnaryOperator;

public class MonteCarloMathLibrary {
    public static int[] lcmGenerate(int n, int a, int c, int m, int z0) {
        int[] seq = new int[n];
        int z = z0;
        for (int i = 0; i < n; i++) {
            z = (a * z + c) % m;
            seq[i] = z;
        }
        return seq;
    }

    public static double integrate1D(DoubleUnaryOperator fn, double a, double b, int nSamples, long seed) {
        long state = seed;
        double sum = 0.0;
        for (int i = 0; i < nSamples; i++) {
            state = (1664525L * state + 1013904223L) % 4294967296L;
            double u = state / 4294967296.0;
            sum += fn.applyAsDouble(a + (b - a) * u);
        }
        return ((b - a) * sum) / nSamples;
    }

    public static void main(String[] args) {
        int[] seq = lcmGenerate(5, 25, 15, 96, 1);
        int[] expected = {40, 55, 46, 13, 52};
        for (int i = 0; i < 5; i++) if (seq[i] != expected[i]) throw new AssertionError("LCM mismatch");
        double est = integrate1D(x -> x * x, 0.0, 1.0, 50000, 42L);
        if (Math.abs(est - 1.0 / 3.0) > 0.01) throw new AssertionError("Integral off");
        System.out.printf("[PASS] Java Monte Carlo Math Library | int_0^1 x^2 dx = %.5f%n", est);
    }
}
