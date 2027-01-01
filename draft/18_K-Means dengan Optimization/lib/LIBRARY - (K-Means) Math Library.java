public class KMeansMathLibrary {
    public static double dist2D(double[] a, double[] b) {
        return Math.hypot(a[0] - b[0], a[1] - b[1]);
    }

    public static int[] kMeans2D(double[][] pts, int k, int maxIter) {
        double[][] cents = new double[k][2];
        for (int j = 0; j < k; j++) cents[j] = pts[j].clone();
        int[] labels = new int[pts.length];
        for (int it = 0; it < maxIter; it++) {
            for (int i = 0; i < pts.length; i++) {
                int best = 0;
                double bestD = Double.POSITIVE_INFINITY;
                for (int j = 0; j < k; j++) {
                    double d = dist2D(pts[i], cents[j]);
                    if (d < bestD) { bestD = d; best = j; }
                }
                labels[i] = best;
            }
            double maxShift = 0.0;
            for (int j = 0; j < k; j++) {
                double sx = 0, sy = 0; int cnt = 0;
                for (int i = 0; i < pts.length; i++) if (labels[i] == j) { sx += pts[i][0]; sy += pts[i][1]; cnt++; }
                if (cnt > 0) {
                    double[] nc = {sx / cnt, sy / cnt};
                    maxShift = Math.max(maxShift, dist2D(cents[j], nc));
                    cents[j] = nc;
                }
            }
            if (maxShift < 1e-6) break;
        }
        return labels;
    }

    public static void main(String[] args) {
        double[][] pts = {{0, 0}, {0.5, 0.2}, {10, 10}, {10.4, 9.8}};
        int[] labels = kMeans2D(pts, 2, 50);
        if (labels[0] != labels[1] || labels[2] != labels[3] || labels[0] == labels[2]) {
            throw new AssertionError("K-Means clustering mismatch");
        }
        System.out.printf("[PASS] Java K-Means Math Library | labels=[%d,%d,%d,%d]%n", labels[0], labels[1], labels[2], labels[3]);
    }
}
