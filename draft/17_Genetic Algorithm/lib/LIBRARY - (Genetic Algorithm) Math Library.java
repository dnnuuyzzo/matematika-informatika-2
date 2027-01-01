public class GeneticAlgorithmMathLibrary {
    public static double pathWeight(int[] path, double[][] matrix, double limit) {
        if (path.length < 2) return -1.0;
        double total = 0.0;
        for (int i = 0; i < path.length - 1; i++) {
            double w = matrix[path[i]][path[i + 1]];
            if (w >= limit) return -1.0;
            total += w;
        }
        return total;
    }

    public static double fitnessScore(int[] path, double[][] matrix, double limit) {
        double w = pathWeight(path, matrix, limit);
        return w < 0 ? 0.0 : Math.max(0.0, limit - w);
    }

    public static double[] ftpMetrics(double pingMs, double fileSizeMb) {
        double p = Math.max(pingMs, 1.0);
        double rate = (64000.0 * 8.0) / (p * 10.0);
        double sec = (fileSizeMb * 1024.0) / rate;
        return new double[]{rate, sec};
    }

    public static void main(String[] args) {
        double inf = 9999.0;
        double[][] M = {
            {inf, 6, inf, inf, 1},
            {6, inf, 2, 2, inf},
            {inf, 2, inf, 1, inf},
            {inf, 2, 1, inf, 1},
            {1, inf, inf, 1, inf}
        };
        int[] path = {0, 4, 3, 2};
        double w = pathWeight(path, M, inf);
        double f = fitnessScore(path, M, inf);
        if (w != 3.0 || f != 9996.0) throw new AssertionError("GA path metrics mismatch");
        System.out.printf("[PASS] Java Genetic Algorithm Math Library | weight=%.1f, fitness=%.1f%n", w, f);
    }
}
