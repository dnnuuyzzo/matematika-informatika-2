/**
 * Library Matematis Mandiri untuk Short-Time Fourier Transform (STFT) - Java.
 *
 * Implementasi penuh dari nol menggunakan Java standar tanpa pustaka DSP eksternal,
 * mencakup fungsi jendela Hamming/Hann/Rectangular, algoritma Cooley-Tukey Radix-2
 * FFT & IFFT, frame blocking, Forward Discrete STFT satu sisi, Inverse STFT
 * Weighted Overlap-Add, serta estimasi frekuensi dasar (f0) sub-bin.
 *
 * RUMUS MATEMATIS:
 *   Hamming : w[n] = 0.54 - 0.46 * cos(2 * pi * n / (M - 1))
 *   Hann    : w[n] = 0.5 * (1 - cos(2 * pi * n / (M - 1)))
 *   STFT    : X[m, k] = sum_{n=0}^{M-1} x[m*H + n] * w[n] * exp(-i * 2*pi*k*n / N_fft)
 *   ISTFT   : x_hat[n] = (sum_m w[n - m*H] * Re(IFFT(X[m,.]))[n - m*H]) / (sum_m w^2[n - m*H])
 *   Sumbu   : f_k = k * f_s / N_fft,   t_m = (m*H + M/2) / f_s
 */

import java.util.Locale;

public class ShortTimeFourierTransformMathLibrary {

    /**
     * Struktur penyimpanan hasil komputasi Forward Discrete STFT satu sisi.
     */
    public static class StftResult {
        public final double[] freqs;
        public final double[] times;
        public final double[][] real;
        public final double[][] imag;
        public final double[][] magnitude;
        public final double[][] db;
        public final int nFft;

        public StftResult(
            double[] freqs,
            double[] times,
            double[][] real,
            double[][] imag,
            double[][] magnitude,
            double[][] db,
            int nFft
        ) {
            this.freqs = freqs;
            this.times = times;
            this.real = real;
            this.imag = imag;
            this.magnitude = magnitude;
            this.db = db;
            this.nFft = nFft;
        }
    }

    /** Memeriksa apakah bilangan bulat positif n adalah pangkat dua (2^p). */
    public static boolean isPowerOfTwo(int n) {
        return n > 0 && (n & (n - 1)) == 0;
    }

    /** Mengembalikan bilangan pangkat dua terkecil >= n. */
    public static int nextPowerOfTwo(int n) {
        if (n < 1) {
            throw new IllegalArgumentException("Nilai n harus >= 1, diterima: " + n);
        }
        int p = 1;
        while (p < n) {
            p <<= 1;
        }
        return p;
    }

    /**
     * Membangun fungsi jendela Hamming: w[n] = 0.54 - 0.46 * cos(2*pi*n / (M - 1)).
     */
    public static double[] hammingWindow(int length) {
        if (length < 1) {
            throw new IllegalArgumentException("Panjang jendela harus >= 1.");
        }
        double[] w = new double[length];
        if (length == 1) {
            w[0] = 1.0;
            return w;
        }
        double denom = length - 1.0;
        for (int n = 0; n < length; n++) {
            w[n] = 0.54 - 0.46 * Math.cos((2.0 * Math.PI * n) / denom);
        }
        return w;
    }

    /**
     * Membangun fungsi jendela Hann: w[n] = 0.5 * (1 - cos(2*pi*n / (M - 1))).
     */
    public static double[] hannWindow(int length) {
        if (length < 1) {
            throw new IllegalArgumentException("Panjang jendela harus >= 1.");
        }
        double[] w = new double[length];
        if (length == 1) {
            w[0] = 1.0;
            return w;
        }
        double denom = length - 1.0;
        for (int n = 0; n < length; n++) {
            w[n] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / denom));
        }
        return w;
    }

    /** Membangun fungsi jendela Rectangular: w[n] = 1. */
    public static double[] rectangularWindow(int length) {
        if (length < 1) {
            throw new IllegalArgumentException("Panjang jendela harus >= 1.");
        }
        double[] w = new double[length];
        for (int n = 0; n < length; n++) {
            w[n] = 1.0;
        }
        return w;
    }

    /** Memilih array jendela berdasarkan jenis ('hamming', 'hann', 'rectangular'). */
    public static double[] getWindow(String windowType, int length) {
        String key = windowType.trim().toLowerCase(Locale.US);
        if ("hamming".equals(key)) return hammingWindow(length);
        if ("hann".equals(key) || "hanning".equals(key)) return hannWindow(length);
        if ("rectangular".equals(key) || "rect".equals(key)) return rectangularWindow(length);
        throw new IllegalArgumentException("Jenis jendela tidak dikenali: " + windowType);
    }

    /**
     * Menghitung DFT langsung O(N^2) untuk verifikasi akurasi Radix-2 FFT.
     * RUMUS MATEMATIS: X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2*pi*k*n / N)
     */
    public static double[][] dftDirect(double[] x) {
        int nLen = x.length;
        double[] re = new double[nLen];
        double[] im = new double[nLen];
        for (int k = 0; k < nLen; k++) {
            double sRe = 0.0;
            double sIm = 0.0;
            for (int n = 0; n < nLen; n++) {
                double angle = (-2.0 * Math.PI * k * n) / nLen;
                sRe += x[n] * Math.cos(angle);
                sIm += x[n] * Math.sin(angle);
            }
            re[k] = sRe;
            im[k] = sIm;
        }
        return new double[][] { re, im };
    }

    /**
     * Inti algoritma Cooley-Tukey Radix-2 FFT / IFFT iteratif (in-place).
     * RUMUS MATEMATIS:
     *   W_s^r = exp(sign * i * 2*pi*r / s)
     *   U = E + W*O,  V = E - W*O
     */
    public static void cooleyTukeyRadix2(double[] re, double[] im, boolean inverse) {
        int n = re.length;
        if (!isPowerOfTwo(n) || im.length != n) {
            throw new IllegalArgumentException("Panjang Radix-2 FFT harus pangkat dua.");
        }

        // Permutasi bit-reversal
        for (int i = 1, j = 0; i < n; i++) {
            int bit = n >> 1;
            while ((j & bit) != 0) {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if (i < j) {
                double tr = re[i];
                re[i] = re[j];
                re[j] = tr;
                double ti = im[i];
                im[i] = im[j];
                im[j] = ti;
            }
        }

        double sign = inverse ? 1.0 : -1.0;
        for (int size = 2; size <= n; size <<= 1) {
            int half = size >> 1;
            double theta = (sign * 2.0 * Math.PI) / size;
            double wStepRe = Math.cos(theta);
            double wStepIm = Math.sin(theta);

            for (int start = 0; start < n; start += size) {
                double wRe = 1.0;
                double wIm = 0.0;
                for (int r = 0; r < half; r++) {
                    int idxEven = start + r;
                    int idxOdd = idxEven + half;
                    double tRe = wRe * re[idxOdd] - wIm * im[idxOdd];
                    double tIm = wRe * im[idxOdd] + wIm * re[idxOdd];

                    re[idxOdd] = re[idxEven] - tRe;
                    im[idxOdd] = im[idxEven] - tIm;
                    re[idxEven] += tRe;
                    im[idxEven] += tIm;

                    double nextRe = wRe * wStepRe - wIm * wStepIm;
                    wIm = wRe * wStepIm + wIm * wStepRe;
                    wRe = nextRe;
                }
            }
        }

        if (inverse) {
            for (int i = 0; i < n; i++) {
                re[i] /= n;
                im[i] /= n;
            }
        }
    }

    /**
     * Menghitung Forward Discrete STFT satu sisi dari sinyal 1D.
     *
     * RUMUS MATEMATIS:
     *   K       = floor((L - M) / H) + 1
     *   X[m, k] = sum_{n=0}^{M-1} x[m*H + n] * w[n] * exp(-i * 2*pi*k*n / N_fft)
     *   f_k     = k * (fs / N_fft),   t_m = (m*H + M/2) / fs
     */
    public static StftResult stft(
        double[] signal,
        double fs,
        int frameLength,
        int hopSize,
        String windowType,
        int nFft
    ) {
        if (signal == null || signal.length == 0) {
            throw new IllegalArgumentException("Sinyal masukan tidak boleh kosong.");
        }
        if (fs <= 0.0) {
            throw new IllegalArgumentException("Frekuensi cuplik fs harus > 0.");
        }
        if (frameLength < 2 || frameLength > signal.length) {
            throw new IllegalArgumentException("frameLength tidak valid terhadap panjang sinyal.");
        }
        if (hopSize <= 0) {
            throw new IllegalArgumentException("hopSize harus > 0.");
        }
        if (nFft < frameLength || !isPowerOfTwo(nFft)) {
            throw new IllegalArgumentException("nFft harus pangkat dua >= frameLength.");
        }

        int numFrames = (signal.length - frameLength) / hopSize + 1;
        int nBins = (nFft >> 1) + 1;
        double[] win = getWindow(windowType, frameLength);

        double[] freqs = new double[nBins];
        for (int k = 0; k < nBins; k++) {
            freqs[k] = (k * fs) / nFft;
        }

        double[] times = new double[numFrames];
        double[][] real = new double[numFrames][nBins];
        double[][] imag = new double[numFrames][nBins];
        double[][] mag = new double[numFrames][nBins];
        double[][] db = new double[numFrames][nBins];

        for (int m = 0; m < numFrames; m++) {
            times[m] = (m * hopSize + frameLength / 2.0) / fs;
            double[] bufRe = new double[nFft];
            double[] bufIm = new double[nFft];
            int start = m * hopSize;
            for (int n = 0; n < frameLength; n++) {
                bufRe[n] = signal[start + n] * win[n];
            }
            cooleyTukeyRadix2(bufRe, bufIm, false);
            for (int k = 0; k < nBins; k++) {
                real[m][k] = bufRe[k];
                imag[m][k] = bufIm[k];
                double magVal = Math.hypot(bufRe[k], bufIm[k]);
                mag[m][k] = magVal;
                db[m][k] = 20.0 * Math.log10(magVal + 1e-12);
            }
        }
        return new StftResult(freqs, times, real, imag, mag, db, nFft);
    }

    /**
     * Merekonstruksi sinyal domain waktu dari hasil STFT (Weighted Overlap-Add).
     *
     * RUMUS MATEMATIS:
     *   x_hat[n] = (sum_m w[n - m*H] * Re(IFFT(X[m,.]))[n - m*H]) / (sum_m w^2[n - m*H])
     */
    public static double[] istft(
        StftResult res,
        int frameLength,
        int hopSize,
        String windowType,
        int originalLength
    ) {
        int numFrames = res.real.length;
        int nBins = res.real[0].length;
        int nFft = res.nFft;
        double[] win = getWindow(windowType, frameLength);

        int outLen = (numFrames - 1) * hopSize + frameLength;
        double[] num = new double[outLen];
        double[] den = new double[outLen];

        for (int m = 0; m < numFrames; m++) {
            double[] bufRe = new double[nFft];
            double[] bufIm = new double[nFft];
            for (int k = 0; k < nBins; k++) {
                bufRe[k] = res.real[m][k];
                bufIm[k] = res.imag[m][k];
            }
            for (int k = 1; k < nBins - 1; k++) {
                bufRe[nFft - k] = res.real[m][k];
                bufIm[nFft - k] = -res.imag[m][k];
            }
            cooleyTukeyRadix2(bufRe, bufIm, true);
            int start = m * hopSize;
            for (int n = 0; n < frameLength; n++) {
                num[start + n] += bufRe[n] * win[n];
                den[start + n] += win[n] * win[n];
            }
        }

        double[] output = new double[originalLength];
        int copyLen = Math.min(originalLength, outLen);
        for (int i = 0; i < copyLen; i++) {
            output[i] = den[i] > 1e-12 ? (num[i] / den[i]) : 0.0;
        }
        return output;
    }

    /**
     * Mengestimasi frekuensi dasar (f0) pada frame berenergi puncak dengan
     * interpolasi parabola sub-bin.
     */
    public static double estimateFundamentalFrequency(
        double[] signal,
        double fs,
        int frameLength,
        int hopSize,
        String windowType,
        int nFft,
        double fMin,
        double fMax
    ) {
        StftResult res = stft(signal, fs, frameLength, hopSize, windowType, nFft);
        int peakFrame = 0;
        double maxEnergy = -1.0;
        for (int m = 0; m < res.magnitude.length; m++) {
            double energy = 0.0;
            for (double v : res.magnitude[m]) {
                energy += v * v;
            }
            if (energy > maxEnergy) {
                maxEnergy = energy;
                peakFrame = m;
            }
        }

        double[] spec = res.magnitude[peakFrame];
        int peakBin = -1;
        double maxMag = -1.0;
        for (int k = 0; k < res.freqs.length; k++) {
            if (res.freqs[k] >= fMin && res.freqs[k] <= fMax && spec[k] > maxMag) {
                maxMag = spec[k];
                peakBin = k;
            }
        }

        double refinedBin = peakBin;
        if (peakBin > 0 && peakBin < spec.length - 1) {
            double alpha = Math.log(spec[peakBin - 1] + 1e-12);
            double beta = Math.log(spec[peakBin] + 1e-12);
            double gamma = Math.log(spec[peakBin + 1] + 1e-12);
            double denom = alpha - 2.0 * beta + gamma;
            if (Math.abs(denom) > 1e-15) {
                double delta = Math.max(-0.5, Math.min(0.5, (0.5 * (alpha - gamma)) / denom));
                refinedBin = peakBin + delta;
            }
        }
        return (refinedBin * fs) / nFft;
    }

    /** Self-test mandiri untuk memverifikasi seluruh komponen STFT Java. */
    public static void main(String[] args) {
        // 1. Uji simetri & nilai batas jendela Hamming dan Hann
        int mWin = 65;
        double[] wHam = hammingWindow(mWin);
        double[] wHan = hannWindow(mWin);
        if (Math.abs(wHam[0] - 0.08) > 1e-12 || Math.abs(wHam[32] - 1.0) > 1e-12) {
            throw new AssertionError("Gagal verifikasi jendela Hamming.");
        }
        if (Math.abs(wHan[0]) > 1e-12 || Math.abs(wHan[32] - 1.0) > 1e-12) {
            throw new AssertionError("Gagal verifikasi jendela Hann.");
        }

        // 2. Uji Radix-2 FFT vs DFT langsung
        int nTest = 64;
        double[] x = new double[nTest];
        double[] re = new double[nTest];
        double[] im = new double[nTest];
        for (int n = 0; n < nTest; n++) {
            x[n] = Math.sin((2.0 * Math.PI * 5 * n) / nTest) + 0.4 * Math.cos((2.0 * Math.PI * 11 * n) / nTest);
            re[n] = x[n];
        }
        double[][] dft = dftDirect(x);
        cooleyTukeyRadix2(re, im, false);
        for (int k = 0; k < nTest; k++) {
            if (Math.abs(re[k] - dft[0][k]) > 1e-11 || Math.abs(im[k] - dft[1][k]) > 1e-11) {
                throw new AssertionError("FFT Radix-2 tidak cocok dengan DFT langsung.");
            }
        }

        // 3. Uji deteksi frekuensi sinyal non-stasioner 2-segmen (200 Hz -> 600 Hz)
        double fs = 4096.0;
        int len = 4096;
        double[] sig = new double[len];
        for (int n = 0; n < len; n++) {
            double t = n / fs;
            sig[n] = (t < 0.5)
                ? Math.sin(2.0 * Math.PI * 200.0 * t)
                : Math.sin(2.0 * Math.PI * 600.0 * t);
        }
        StftResult res = stft(sig, fs, 256, 64, "hamming", 1024);
        for (int m = 0; m < res.times.length; m++) {
            int peakK = 0;
            for (int k = 1; k < res.magnitude[m].length; k++) {
                if (res.magnitude[m][k] > res.magnitude[m][peakK]) peakK = k;
            }
            double domFreq = res.freqs[peakK];
            if (res.times[m] >= 0.08 && res.times[m] <= 0.40 && Math.abs(domFreq - 200.0) > 6.0) {
                throw new AssertionError("Gagal deteksi segmen 200 Hz.");
            }
            if (res.times[m] >= 0.60 && res.times[m] <= 0.92 && Math.abs(domFreq - 600.0) > 6.0) {
                throw new AssertionError("Gagal deteksi segmen 600 Hz.");
            }
        }

        // 4. Uji rekonstruksi STFT -> ISTFT pada interior (< 1e-10)
        double[] rec = istft(res, 256, 64, "hamming", len);
        double maxInteriorErr = 0.0;
        for (int n = 256; n < len - 256; n++) {
            maxInteriorErr = Math.max(maxInteriorErr, Math.abs(rec[n] - sig[n]));
        }
        if (maxInteriorErr >= 1e-10) {
            throw new AssertionError("Galat rekonstruksi ISTFT melebihi batas: " + maxInteriorErr);
        }

        // 5. Uji estimasi f0 sub-bin (470.53 Hz)
        double fsTone = 16000.0;
        double[] tone = new double[16000];
        for (int n = 0; n < tone.length; n++) {
            double t = n / fsTone;
            double env = (1.0 - Math.exp(-t / 0.004)) * Math.exp(-t / 0.25);
            tone[n] = env * Math.sin(2.0 * Math.PI * 470.53 * t);
        }
        double f0Est = estimateFundamentalFrequency(tone, fsTone, 2048, 512, "hamming", 8192, 50.0, 4000.0);
        if (Math.abs(f0Est - 470.53) > 0.25) {
            throw new AssertionError("Estimasi f0 sub-bin meleset: " + f0Est);
        }

        // 6. Uji validasi input
        boolean caught = false;
        try {
            stft(sig, fs, 256, 0, "hamming", 1024);
        } catch (IllegalArgumentException ex) {
            caught = true;
        }
        if (!caught) {
            throw new AssertionError("Validasi hopSize <= 0 gagal memunculkan eksepsi.");
        }

        System.out.printf(
            Locale.US,
            "[PASS] Java STFT Math Library | Max ISTFT interior err = %.2e | f0 est = %.2f Hz%n",
            maxInteriorErr,
            f0Est
        );
    }
}
