/**
 * Library Matematis Mandiri untuk Fast Fourier Transform (FFT) Radix-2 - Java.
 *
 * Mengimplementasikan Cooley-Tukey Radix-2 DIT FFT (rekursif dan iteratif
 * butterfly in-place), Inverse FFT berbasis konjugasi kompleks, DFT langsung
 * O(N^2), penghilangan noise domain frekuensi (Hard & Soft Thresholding),
 * perhitungan SNR/MSE, verifikasi Teorema Parseval, dan self-test di metode main.
 *
 * RUMUS MATEMATIS:
 * 1. Butterfly Cooley-Tukey Radix-2 DIT (N = 2^m):
 *    X[k]       = E[k] + W_N^k * O[k]
 *    X[k + N/2] = E[k] - W_N^k * O[k]
 *    W_N^k      = cos(2*pi*k / N) - i*sin(2*pi*k / N)
 * 2. Inverse FFT:
 *    x[n] = (1 / N) * conj( FFT( conj(X[k]) ) )
 * 3. Ambang Spektral:
 *    M_bar = (1 / N) * sum_{k=0}^{N-1} |X[k]|,   tau = gamma * M_bar
 * 4. SNR (dB) = 10 * log10( sum(s[n]^2) / sum((s[n] - s_hat[n])^2) )
 */

import java.util.Locale;
import java.util.Random;

public class FastFourierTransformMathLibrary {

    /**
     * Representasi bilangan kompleks z = re + i*im beserta operasi aritmetika.
     */
    public static final class Complex {
        public final double re;
        public final double im;

        public Complex(double re, double im) {
            this.re = re;
            this.im = im;
        }

        public Complex add(Complex o) {
            return new Complex(re + o.re, im + o.im);
        }

        public Complex sub(Complex o) {
            return new Complex(re - o.re, im - o.im);
        }

        public Complex mul(Complex o) {
            return new Complex(re * o.re - im * o.im, re * o.im + im * o.re);
        }

        public Complex scale(double faktor) {
            return new Complex(re * faktor, im * faktor);
        }

        public Complex conjugate() {
            return new Complex(re, -im);
        }

        public double abs() {
            return Math.hypot(re, im);
        }
    }

    /** Memeriksa apakah bilangan bulat n merupakan pangkat dua (N = 2^m). */
    public static boolean isPowerOfTwo(int n) {
        return n > 0 && (n & (n - 1)) == 0;
    }

    /** Mengembalikan bilangan pangkat dua terkecil yang >= n. */
    public static int nextPowerOfTwo(int n) {
        if (n <= 0) {
            throw new IllegalArgumentException("Panjang sinyal harus > 0.");
        }
        int p = 1;
        while (p < n) {
            p <<= 1;
        }
        return p;
    }

    /** Mengonversi sinyal riil menjadi array kompleks (dengan zero-padding opsional). */
    private static Complex[] siapkanRadix2(Complex[] x, boolean pad) {
        if (x == null || x.length == 0) {
            throw new IllegalArgumentException("Deret masukan tidak boleh kosong.");
        }
        if (!isPowerOfTwo(x.length)) {
            if (!pad) {
                throw new IllegalArgumentException(
                    "Algoritma Radix-2 FFT memerlukan panjang pangkat dua (N=" + x.length + ")."
                );
            }
            int target = nextPowerOfTwo(x.length);
            Complex[] terpad = new Complex[target];
            System.arraycopy(x, 0, terpad, 0, x.length);
            for (int i = x.length; i < target; i++) {
                terpad[i] = new Complex(0.0, 0.0);
            }
            return terpad;
        }
        Complex[] salin = new Complex[x.length];
        System.arraycopy(x, 0, salin, 0, x.length);
        return salin;
    }

    /** Mengonversi array double riil ke array Complex. */
    public static Complex[] keKompleks(double[] x) {
        Complex[] hasil = new Complex[x.length];
        for (int i = 0; i < x.length; i++) {
            hasil[i] = new Complex(x[i], 0.0);
        }
        return hasil;
    }

    /**
     * Menghitung DFT langsung O(N^2) sebagai referensi pembanding matematis.
     */
    public static Complex[] dftNaive(Complex[] x) {
        int n = x.length;
        double duaPiPerN = (2.0 * Math.PI) / n;
        Complex[] hasil = new Complex[n];
        for (int k = 0; k < n; k++) {
            double re = 0.0;
            double im = 0.0;
            for (int idxN = 0; idxN < n; idxN++) {
                double theta = duaPiPerN * k * idxN;
                Complex w = new Complex(Math.cos(theta), -Math.sin(theta));
                Complex prod = x[idxN].mul(w);
                re += prod.re;
                im += prod.im;
            }
            hasil[k] = new Complex(re, im);
        }
        return hasil;
    }

    /**
     * Menghitung Cooley-Tukey Radix-2 DIT FFT secara rekursif O(N log_2 N).
     */
    public static Complex[] fftRadix2Recursive(Complex[] x, boolean pad) {
        Complex[] data = siapkanRadix2(x, pad);
        return rekursiFft(data);
    }

    private static Complex[] rekursiFft(Complex[] arr) {
        int n = arr.length;
        if (n == 1) {
            return arr;
        }
        int setengah = n / 2;
        Complex[] genap = new Complex[setengah];
        Complex[] ganjil = new Complex[setengah];
        for (int i = 0; i < setengah; i++) {
            genap[i] = arr[2 * i];
            ganjil[i] = arr[2 * i + 1];
        }
        Complex[] E = rekursiFft(genap);
        Complex[] O = rekursiFft(ganjil);

        Complex[] hasil = new Complex[n];
        double duaPiPerN = (2.0 * Math.PI) / n;
        for (int k = 0; k < setengah; k++) {
            double theta = duaPiPerN * k;
            Complex twiddle = new Complex(Math.cos(theta), -Math.sin(theta));
            Complex tVal = twiddle.mul(O[k]);
            hasil[k] = E[k].add(tVal);
            hasil[k + setengah] = E[k].sub(tVal);
        }
        return hasil;
    }

    /**
     * Menghitung Cooley-Tukey Radix-2 DIT FFT secara iteratif butterfly in-place.
     */
    public static Complex[] fftRadix2Iterative(Complex[] x, boolean pad) {
        Complex[] data = siapkanRadix2(x, pad);
        int n = data.length;
        int bits = Integer.numberOfTrailingZeros(n);

        // Permutasi bit-reversal
        Complex[] arr = new Complex[n];
        for (int i = 0; i < n; i++) {
            int rev = 0;
            int tmp = i;
            for (int b = 0; b < bits; b++) {
                rev = (rev << 1) | (tmp & 1);
                tmp >>= 1;
            }
            arr[rev] = data[i];
        }

        // Tahapan butterfly iteratif m = 2, 4, 8, ..., N
        for (int m = 2; m <= n; m <<= 1) {
            int setengah = m >> 1;
            double sudut = (-2.0 * Math.PI) / m;
            Complex wLangkah = new Complex(Math.cos(sudut), Math.sin(sudut));
            for (int awal = 0; awal < n; awal += m) {
                Complex w = new Complex(1.0, 0.0);
                for (int k = 0; k < setengah; k++) {
                    Complex u = arr[awal + k];
                    Complex v = w.mul(arr[awal + k + setengah]);
                    arr[awal + k] = u.add(v);
                    arr[awal + k + setengah] = u.sub(v);
                    w = w.mul(wLangkah);
                }
            }
        }
        return arr;
    }

    /**
     * Menghitung Inverse FFT berbasis sifat konjugasi: x[n] = (1/N)*conj(FFT(conj(X))).
     */
    public static Complex[] ifftRadix2(Complex[] X, boolean pad) {
        Complex[] data = siapkanRadix2(X, pad);
        Complex[] konjMasuk = new Complex[data.length];
        for (int i = 0; i < data.length; i++) {
            konjMasuk[i] = data[i].conjugate();
        }
        Complex[] hasilFft = fftRadix2Iterative(konjMasuk, false);
        Complex[] hasil = new Complex[hasilFft.length];
        double skala = 1.0 / hasilFft.length;
        for (int i = 0; i < hasilFft.length; i++) {
            hasil[i] = hasilFft[i].conjugate().scale(skala);
        }
        return hasil;
    }

    /**
     * Menghilangkan noise sinyal riil menggunakan thresholding spektrum FFT mandiri.
     */
    public static double[] denoiseSpektralFft(double[] sinyal, double faktorGamma, boolean softMode) {
        int panjangAsli = sinyal.length;
        Complex[] X = fftRadix2Iterative(keKompleks(sinyal), true);
        int n = X.length;

        double jumlahMag = 0.0;
        double[] mags = new double[n];
        for (int k = 0; k < n; k++) {
            mags[k] = X[k].abs();
            jumlahMag += mags[k];
        }
        double ambang = faktorGamma * (jumlahMag / n);

        Complex[] xFilter = new Complex[n];
        for (int k = 0; k < n; k++) {
            double m = mags[k];
            if (!softMode) {
                xFilter[k] = (m >= ambang) ? X[k] : new Complex(0.0, 0.0);
            } else {
                xFilter[k] = (m > ambang) ? X[k].scale((m - ambang) / m) : new Complex(0.0, 0.0);
            }
        }

        Complex[] xRek = ifftRadix2(xFilter, false);
        double[] bersih = new double[panjangAsli];
        for (int i = 0; i < panjangAsli; i++) {
            bersih[i] = xRek[i].re;
        }
        return bersih;
    }

    /** Menghitung Signal-to-Noise Ratio (SNR) dalam satuan dB. */
    public static double hitungSnrDb(double[] ref, double[] uji) {
        double dayaSinyal = 0.0;
        double dayaGalat = 0.0;
        for (int i = 0; i < ref.length; i++) {
            dayaSinyal += ref[i] * ref[i];
            double d = ref[i] - uji[i];
            dayaGalat += d * d;
        }
        return 10.0 * Math.log10(dayaSinyal / dayaGalat);
    }

    /** Menghitung selisih energi Teorema Parseval antara domain waktu dan frekuensi. */
    public static double selisihParseval(double[] x, Complex[] X) {
        double eWaktu = 0.0;
        double eFreq = 0.0;
        for (int i = 0; i < x.length; i++) {
            eWaktu += x[i] * x[i];
            double m = X[i].abs();
            eFreq += m * m;
        }
        return Math.abs(eWaktu - (eFreq / x.length));
    }

    /**
     * Menjalankan self-test lengkap untuk memverifikasi akurasi FFT, IFFT, Parseval,
     * validasi panjang bukan pangkat dua, dan peningkatan SNR denoising.
     */
    public static void main(String[] args) {
        int n = 256;
        double[] sinyalAsli = new double[n];
        double[] sinyalBerderau = new double[n];
        Random rng = new Random(42L);

        for (int i = 0; i < n; i++) {
            sinyalAsli[i] =
                Math.sin((2.0 * Math.PI * 10.0 * i) / n)
                    + 0.6 * Math.cos((2.0 * Math.PI * 28.0 * i) / n);
            sinyalBerderau[i] = sinyalAsli[i] + 0.4 * rng.nextGaussian();
        }

        Complex[] cAsli = keKompleks(sinyalAsli);
        Complex[] refDft = dftNaive(cAsli);
        Complex[] resRec = fftRadix2Recursive(cAsli, false);
        Complex[] resItr = fftRadix2Iterative(cAsli, false);

        double errRec = 0.0;
        double errItr = 0.0;
        for (int k = 0; k < n; k++) {
            errRec = Math.max(errRec, resRec[k].sub(refDft[k]).abs());
            errItr = Math.max(errItr, resItr[k].sub(refDft[k]).abs());
        }
        if (errRec >= 1e-10 || errItr >= 1e-10) {
            throw new AssertionError("FFT tidak setara dengan DFT naive.");
        }

        Complex[] xRek = ifftRadix2(resItr, false);
        double errIfft = 0.0;
        for (int i = 0; i < n; i++) {
            errIfft = Math.max(errIfft, Math.abs(sinyalAsli[i] - xRek[i].re));
            errIfft = Math.max(errIfft, Math.abs(xRek[i].im));
        }
        double errParseval = selisihParseval(sinyalAsli, resItr);
        if (errIfft >= 1e-10 || errParseval >= 1e-10) {
            throw new AssertionError("Verifikasi IFFT atau Parseval gagal.");
        }

        double snrAwal = hitungSnrDb(sinyalAsli, sinyalBerderau);
        double[] hasilHard = denoiseSpektralFft(sinyalBerderau, 2.0, false);
        double[] hasilSoft = denoiseSpektralFft(sinyalBerderau, 2.0, true);
        double snrHard = hitungSnrDb(sinyalAsli, hasilHard);
        double snrSoft = hitungSnrDb(sinyalAsli, hasilSoft);
        if ((snrHard - snrAwal) <= 4.0 || (snrSoft - snrAwal) <= 4.0) {
            throw new AssertionError("Peningkatan SNR denoising terlalu kecil.");
        }

        boolean memicuError = false;
        try {
            fftRadix2Iterative(keKompleks(new double[] {1.0, 2.0, 3.0}), false);
        } catch (IllegalArgumentException e) {
            memicuError = true;
        }
        if (!memicuError) {
            throw new AssertionError("Panjang bukan pangkat dua harus memicu pengecualian.");
        }

        System.out.printf(
            Locale.US,
            "[PASS] Java FFT Math Library | errRec=%.2e | errItr=%.2e | errIFFT=%.2e | errParseval=%.2e | SNR %.2f -> Hard %.2f dB / Soft %.2f dB%n",
            errRec,
            errItr,
            errIfft,
            errParseval,
            snrAwal,
            snrHard,
            snrSoft
        );
    }
}
