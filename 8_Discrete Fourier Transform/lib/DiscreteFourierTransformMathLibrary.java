/**
 * Library Matematis Mandiri untuk Discrete Fourier Transform (DFT) - Java.
 *
 * Kelas ini mengimplementasikan Forward DFT, Inverse DFT (IDFT), spektrum
 * amplitudo satu sisi, spektrum magnitudo, spektrum fase, pemetaan frekuensi
 * diskrit, verifikasi Teorema Parseval, dan verifikasi simetri konjugat dari
 * definisi matematis murni, dilengkapi self-test di metode main.
 *
 * RUMUS MATEMATIS:
 * 1. Forward DFT:
 *    X[k] = sum_{n=0}^{N-1} x[n] * [cos(2*pi*k*n / N) - i*sin(2*pi*k*n / N)]
 * 2. Inverse DFT (IDFT):
 *    x[n] = (1 / N) * sum_{k=0}^{N-1} X[k] * [cos(2*pi*k*n / N) + i*sin(2*pi*k*n / N)]
 * 3. Spektrum amplitudo satu sisi:
 *    A[0] = |X[0]| / N,  A[k] = 2*|X[k]| / N (0 < k < N/2),  A[N/2] = |X[N/2]| / N
 * 4. Spektrum fase:
 *    phi[k] = atan2(Im(X[k]), Re(X[k]))
 * 5. Teorema Parseval:
 *    sum_{n=0}^{N-1} |x[n]|^2 = (1 / N) * sum_{k=0}^{N-1} |X[k]|^2
 * 6. Simetri konjugat sinyal riil:
 *    X[N - k] = conj(X[k])
 */

import java.util.Locale;

public class DiscreteFourierTransformMathLibrary {

    /**
     * Representasi bilangan kompleks z = re + i*im beserta operasi dasar.
     */
    public static final class Complex {
        public final double re;
        public final double im;

        public Complex(double re, double im) {
            this.re = re;
            this.im = im;
        }

        /** Menghitung magnitudo |z| = sqrt(re^2 + im^2). */
        public double abs() {
            return Math.hypot(re, im);
        }

        /** Menghitung konjugat kompleks conj(z) = re - i*im. */
        public Complex conjugate() {
            return new Complex(re, -im);
        }

        /** Menghitung sudut fase arg(z) = atan2(im, re) dalam radian. */
        public double phase() {
            return Math.atan2(im, re);
        }
    }

    /**
     * Menghitung Forward DFT O(N^2) untuk sinyal riil x[0..N-1].
     *
     * RUMUS MATEMATIS:
     *   X[k] = sum_{n=0}^{N-1} x[n] * [cos(2*pi*k*n / N) - i*sin(2*pi*k*n / N)]
     */
    public static Complex[] dftManual(double[] x) {
        if (x == null || x.length == 0) {
            throw new IllegalArgumentException("Deret masukan x tidak boleh kosong.");
        }
        int n = x.length;
        double duaPiPerN = (2.0 * Math.PI) / n;
        Complex[] hasil = new Complex[n];

        for (int k = 0; k < n; k++) {
            double jumlahRe = 0.0;
            double jumlahIm = 0.0;
            double sudutDasar = duaPiPerN * k;
            for (int idxN = 0; idxN < n; idxN++) {
                double theta = sudutDasar * idxN;
                jumlahRe += x[idxN] * Math.cos(theta);
                jumlahIm -= x[idxN] * Math.sin(theta);
            }
            hasil[k] = new Complex(jumlahRe, jumlahIm);
        }
        return hasil;
    }

    /**
     * Menghitung Inverse DFT (IDFT) O(N^2) dari koefisien kompleks X[0..N-1].
     *
     * RUMUS MATEMATIS:
     *   x[n] = (1 / N) * sum_{k=0}^{N-1} X[k] * [cos(2*pi*k*n / N) + i*sin(2*pi*k*n / N)]
     */
    public static Complex[] idftManual(Complex[] X) {
        if (X == null || X.length == 0) {
            throw new IllegalArgumentException("Deret koefisien X tidak boleh kosong.");
        }
        int n = X.length;
        double duaPiPerN = (2.0 * Math.PI) / n;
        Complex[] hasil = new Complex[n];

        for (int idxN = 0; idxN < n; idxN++) {
            double jumlahRe = 0.0;
            double jumlahIm = 0.0;
            double sudutDasar = duaPiPerN * idxN;
            for (int k = 0; k < n; k++) {
                double theta = sudutDasar * k;
                double cosT = Math.cos(theta);
                double sinT = Math.sin(theta);
                jumlahRe += X[k].re * cosT - X[k].im * sinT;
                jumlahIm += X[k].re * sinT + X[k].im * cosT;
            }
            hasil[idxN] = new Complex(jumlahRe / n, jumlahIm / n);
        }
        return hasil;
    }

    /**
     * Memetakan bin frekuensi satu sisi f_k = k * (fs / N) untuk k = 0..N/2.
     */
    public static double[] binFrekuensiSatuSisi(int n, double fs) {
        if (n <= 0 || fs <= 0.0) {
            throw new IllegalArgumentException("Nilai n dan fs harus lebih besar dari 0.");
        }
        int batas = (n / 2) + 1;
        double df = fs / n;
        double[] freqs = new double[batas];
        for (int k = 0; k < batas; k++) {
            freqs[k] = k * df;
        }
        return freqs;
    }

    /**
     * Menghitung spektrum amplitudo satu sisi untuk sinyal riil.
     */
    public static double[] spektrumAmplitudo(Complex[] X) {
        int n = X.length;
        int batas = (n / 2) + 1;
        double[] amp = new double[batas];
        for (int k = 0; k < batas; k++) {
            amp[k] = (2.0 * X[k].abs()) / n;
        }
        amp[0] = X[0].abs() / n;
        if (n % 2 == 0 && batas > 1) {
            amp[batas - 1] = X[batas - 1].abs() / n;
        }
        return amp;
    }

    /**
     * Menghitung spektrum fase satu sisi dalam radian dengan ambang magnitudo opsional.
     */
    public static double[] spektrumFase(Complex[] X, double ambangMagnitudo) {
        int batas = (X.length / 2) + 1;
        double[] fase = new double[batas];
        for (int k = 0; k < batas; k++) {
            fase[k] = X[k].abs() >= ambangMagnitudo ? X[k].phase() : 0.0;
        }
        return fase;
    }

    /**
     * Menghitung selisih absolut energi domain waktu dan frekuensi (Teorema Parseval).
     */
    public static double selisihParseval(double[] x, Complex[] X) {
        int n = x.length;
        double energiWaktu = 0.0;
        double energiFrekuensi = 0.0;
        for (int i = 0; i < n; i++) {
            energiWaktu += x[i] * x[i];
            double m = X[i].abs();
            energiFrekuensi += m * m;
        }
        energiFrekuensi /= n;
        return Math.abs(energiWaktu - energiFrekuensi);
    }

    /**
     * Menghitung galat maksimum simetri konjugat max |X[N - k] - conj(X[k])|.
     */
    public static double galatSimetriKonjugat(Complex[] X) {
        int n = X.length;
        int batas = (n - 1) / 2;
        double galatMaks = 0.0;
        for (int k = 1; k <= batas; k++) {
            Complex a = X[n - k];
            Complex bConj = X[k].conjugate();
            double selisih = Math.hypot(a.re - bConj.re, a.im - bConj.im);
            if (selisih > galatMaks) {
                galatMaks = selisih;
            }
        }
        return galatMaks;
    }

    /**
     * Menjalankan self-test untuk seluruh fungsi utama library DFT.
     */
    public static void main(String[] args) {
        int n = 64;
        double fs = 640.0;
        int kTarget = 5;
        double ampTarget = 1.75;
        double faseTarget = Math.PI / 4.0;

        double[] x = new double[n];
        for (int idx = 0; idx < n; idx++) {
            x[idx] = ampTarget * Math.cos((2.0 * Math.PI * kTarget * idx) / n + faseTarget);
        }

        Complex[] X = dftManual(x);
        double[] freqs = binFrekuensiSatuSisi(n, fs);
        double[] amps = spektrumAmplitudo(X);
        double[] fase = spektrumFase(X, 1e-6);

        if (Math.abs(amps[kTarget] - ampTarget) >= 1e-11) {
            throw new AssertionError("Amplitudo pada bin target tidak sesuai.");
        }
        if (Math.abs(fase[kTarget] - faseTarget) >= 1e-11) {
            throw new AssertionError("Sudut fase pada bin target tidak sesuai.");
        }

        Complex[] xRek = idftManual(X);
        double galatRek = 0.0;
        for (int i = 0; i < n; i++) {
            galatRek = Math.max(galatRek, Math.abs(x[i] - xRek[i].re));
            galatRek = Math.max(galatRek, Math.abs(xRek[i].im));
        }
        if (galatRek >= 1e-11) {
            throw new AssertionError("Galat rekonstruksi IDFT melebihi batas: " + galatRek);
        }

        double galatParseval = selisihParseval(x, X);
        double galatSimetri = galatSimetriKonjugat(X);
        if (galatParseval >= 1e-11 || galatSimetri >= 1e-11) {
            throw new AssertionError("Verifikasi Parseval atau simetri konjugat gagal.");
        }

        boolean memicuError = false;
        try {
            dftManual(new double[0]);
        } catch (IllegalArgumentException e) {
            memicuError = true;
        }
        if (!memicuError) {
            throw new AssertionError("Masukan kosong seharusnya memicu IllegalArgumentException.");
        }

        System.out.printf(
            Locale.US,
            "[PASS] Java DFT Math Library | f=%.1f Hz | A=%.4f | phi=%.4f rad | err_IDFT=%.2e | err_Parseval=%.2e | err_Simetri=%.2e%n",
            freqs[kTarget],
            amps[kTarget],
            fase[kTarget],
            galatRek,
            galatParseval,
            galatSimetri
        );
    }
}
