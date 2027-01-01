import java.util.Random;
import java.util.function.ToDoubleFunction;

public class SimulatedAnnealingMathLibrary {
    public static double dist2D(double[] a, double[] b) {
        return Math.hypot(a[0] - b[0], a[1] - b[1]);
    }

    public static double[] optimize2D(ToDoubleFunction<double[]> costFn, double[] init, long seed) {
        Random rng = new Random(seed);
        double[] curr = init.clone();
        double currCost = costFn.applyAsDouble(curr);
        double[] best = curr.clone();
        double bestCost = currCost;
        double temp = 100.0;
        while (temp > 0.5) {
            for (int i = 0; i < 80; i++) {
                double[] next = {
                    Math.max(0.0, Math.min(40.0, curr[0] + (rng.nextDouble() * 2 - 1) * 4.0)),
                    Math.max(0.0, Math.min(40.0, curr[1] + (rng.nextDouble() * 2 - 1) * 4.0))
                };
                double nc = costFn.applyAsDouble(next);
                double delta = nc - currCost;
                if (delta < 0 || rng.nextDouble() < Math.exp(-delta / temp)) {
                    curr = next; currCost = nc;
                    if (nc < bestCost) { best = next.clone(); bestCost = nc; }
                }
            }
            temp *= 0.92;
        }
        return new double[]{best[0], best[1], bestCost};
    }

    public static void main(String[] args) {
        double[] target = {15.0, 25.0};
        double[] res = optimize2D(p -> Math.pow(dist2D(p, target), 2), new double[]{0.0, 0.0}, 42L);
        if (res[2] > 1.0) throw new AssertionError("SA did not converge");
        System.out.printf("[PASS] Java Simulated Annealing Math Library | best=[%.2f, %.2f], cost=%.4f%n", res[0], res[1], res[2]);
    }
}
