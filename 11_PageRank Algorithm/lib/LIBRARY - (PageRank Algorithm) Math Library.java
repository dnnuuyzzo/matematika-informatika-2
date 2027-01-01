public class PageRankMathLibrary {
    public static double[][] buildGoogleMatrix(double[][] adj, double damping) {
        int n = adj.length;
        double[][] G = new double[n][n];
        for (int i = 0; i < n; i++) {
            double rowSum = 0.0;
            for (double v : adj[i]) rowSum += v;
            for (int j = 0; j < n; j++) {
                double s = rowSum > 0.0 ? adj[i][j] / rowSum : 1.0 / n;
                G[i][j] = damping * s + (1.0 - damping) / n;
            }
        }
        return G;
    }

    public static double[] powerIteration(double[][] G, int maxIter, double tol) {
        int n = G.length;
        double[] scores = new double[n];
        for (int i = 0; i < n; i++) scores[i] = 1.0 / n;
        for (int k = 0; k < maxIter; k++) {
            double[] next = new double[n];
            for (int j = 0; j < n; j++)
                for (int i = 0; i < n; i++) next[j] += scores[i] * G[i][j];
            double diff = 0.0;
            for (int i = 0; i < n; i++) diff += Math.abs(next[i] - scores[i]);
            scores = next;
            if (diff < tol) break;
        }
        return scores;
    }

    public static void main(String[] args) {
        double[][] A = {{0, 1, 0}, {1, 0, 1}, {1, 0, 0}};
        double[][] G = buildGoogleMatrix(A, 0.85);
        double[] s = powerIteration(G, 100, 1e-8);
        double sum = s[0] + s[1] + s[2];
        if (Math.abs(sum - 1.0) > 1e-7) throw new AssertionError("PageRank sum != 1");
        System.out.printf("[PASS] Java PageRank Math Library | scores=[%.4f, %.4f, %.4f]%n", s[0], s[1], s[2]);
    }
}
