public class KalmanFilterMathLibrary {
    private final double q;
    private final double r;
    private double x;
    private double p;

    public KalmanFilterMathLibrary(double q, double r, double x0, double p0) {
        this.q = q; this.r = r; this.x = x0; this.p = p0;
    }

    public double update(double z) {
        double pPred = p + q;
        double gain = pPred / (pPred + r);
        x = x + gain * (z - x);
        p = (1.0 - gain) * pPred;
        return x;
    }

    public static void main(String[] args) {
        double[] noisy = {10.4, 9.5, 10.6, 9.7, 10.2, 9.8, 10.1, 9.9};
        KalmanFilterMathLibrary kf = new KalmanFilterMathLibrary(1e-4, 0.1, noisy[0], 1.0);
        double est = 0.0;
        for (double z : noisy) est = kf.update(z);
        if (Math.abs(est - 10.0) > 0.3) throw new AssertionError("Kalman smoothing failed");
        System.out.printf("[PASS] Java Kalman Filter Math Library | Final est=%.4f%n", est);
    }
}
