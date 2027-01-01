public class FastFourierTransformMathLibrary {
    public static double[][] fft(double[] real, double[] imag) {
        int n = real.length;
        if (n == 1) return new double[][]{{real[0]}, {imag[0]}};
        int half = n / 2;
        double[] er = new double[half], ei = new double[half];
        double[] or = new double[half], oi = new double[half];
        for (int i = 0; i < half; i++) {
            er[i] = real[2 * i]; ei[i] = imag[2 * i];
            or[i] = real[2 * i + 1]; oi[i] = imag[2 * i + 1];
        }
        double[][] ev = fft(er, ei), od = fft(or, oi);
        double[] outR = new double[n], outI = new double[n];
        for (int k = 0; k < half; k++) {
            double ang = -2.0 * Math.PI * k / n;
            double wr = Math.cos(ang), wi = Math.sin(ang);
            double tr = wr * od[0][k] - wi * od[1][k];
            double ti = wr * od[1][k] + wi * od[0][k];
            outR[k] = ev[0][k] + tr; outI[k] = ev[1][k] + ti;
            outR[k + half] = ev[0][k] - tr; outI[k + half] = ev[1][k] - ti;
        }
        return new double[][]{outR, outI};
    }

    public static void main(String[] args) {
        int n = 512, targetFreq = 64;
        double[] re = new double[n], im = new double[n];
        for (int i = 0; i < n; i++) re[i] = Math.sin(2.0 * Math.PI * targetFreq * i / n);
        double[][] spec = fft(re, im);
        int bestBin = 0;
        double bestMag = -1.0;
        for (int k = 0; k < n / 2; k++) {
            double mag = Math.hypot(spec[0][k], spec[1][k]);
            if (mag > bestMag) { bestMag = mag; bestBin = k; }
        }
        if (bestBin != targetFreq) throw new AssertionError("Peak frequency mismatch");
        System.out.printf("[PASS] Java FFT Math Library | Peak bin=%d Hz%n", bestBin);
    }
}
