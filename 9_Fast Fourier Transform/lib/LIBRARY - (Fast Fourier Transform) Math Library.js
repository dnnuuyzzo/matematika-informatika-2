/**
 * Library Matematis Mandiri untuk Fast Fourier Transform (FFT) Radix-2 - Node.js.
 *
 * Mengimplementasikan Cooley-Tukey Radix-2 DIT FFT (rekursif dan iteratif
 * butterfly in-place), Inverse FFT berbasis konjugasi, DFT langsung O(N^2)
 * sebagai pembanding, penghilangan noise domain frekuensi (Hard & Soft
 * Thresholding), metrik SNR/MSE, dan verifikasi Teorema Parseval.
 *
 * RUMUS MATEMATIS:
 * 1. Butterfly Cooley-Tukey Radix-2 DIT (N = 2^m):
 *    X[k]       = E[k] + W_N^k * O[k]
 *    X[k + N/2] = E[k] - W_N^k * O[k]
 *    W_N^k      = cos(2*pi*k / N) - i*sin(2*pi*k / N)
 * 2. Inverse FFT:
 *    x[n] = (1 / N) * conj( FFT( conj(X[k]) ) )
 * 3. Ambang Spektral Denoising:
 *    M_bar = (1 / N) * sum_{k=0}^{N-1} |X[k]|,   tau = gamma * M_bar
 * 4. Signal-to-Noise Ratio:
 *    SNR (dB) = 10 * log10( sum(s[n]^2) / sum((s[n] - s_hat[n])^2) )
 */

"use strict";

/**
 * Mengonversi angka riil atau objek {re, im} ke bilangan kompleks baku.
 * @param {number|{re: number, im: number}} nilai
 * @returns {{re: number, im: number}}
 */
function keKompleks(nilai) {
  if (typeof nilai === "number") {
    return { re: nilai, im: 0.0 };
  }
  return { re: nilai.re, im: nilai.im };
}

/**
 * Mengalikan dua bilangan kompleks a * b.
 * @param {{re: number, im: number}} a
 * @param {{re: number, im: number}} b
 * @returns {{re: number, im: number}}
 */
function kaliKompleks(a, b) {
  return {
    re: a.re * b.re - a.im * b.im,
    im: a.re * b.im + a.im * b.re,
  };
}

/**
 * Memeriksa apakah n adalah bilangan pangkat dua (N = 2^m).
 * @param {number} n
 * @returns {boolean}
 */
function isPowerOfTwo(n) {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

/**
 * Mengembalikan pangkat dua terkecil yang >= n.
 * @param {number} n
 * @returns {number}
 */
function nextPowerOfTwo(n) {
  if (!Number.isInteger(n) || n <= 0) {
    throw new Error("Panjang sinyal harus bilangan bulat > 0.");
  }
  let p = 1;
  while (p < n) {
    p <<= 1;
  }
  return p;
}

/**
 * Menyiapkan array kompleks berpangkat dua (dengan zero-padding jika pad=true).
 * @param {Array<number|{re: number, im: number}>} x
 * @param {boolean} pad
 * @returns {Array<{re: number, im: number}>}
 */
function siapkanRadix2(x, pad) {
  if (!Array.isArray(x) || x.length === 0) {
    throw new Error("Deret masukan tidak boleh kosong.");
  }
  const arr = x.map(keKompleks);
  if (!isPowerOfTwo(arr.length)) {
    if (!pad) {
      throw new Error(`Panjang masukan harus pangkat dua (diterima N=${arr.length}).`);
    }
    const target = nextPowerOfTwo(arr.length);
    while (arr.length < target) {
      arr.push({ re: 0.0, im: 0.0 });
    }
  }
  return arr;
}

/**
 * Menghitung DFT langsung O(N^2) sebagai referensi verifikasi kesetaraan FFT.
 * @param {Array<number|{re: number, im: number}>} x
 * @returns {Array<{re: number, im: number}>}
 */
function dftNaive(x) {
  if (!Array.isArray(x) || x.length === 0) {
    throw new Error("Deret masukan tidak boleh kosong.");
  }
  const n = x.length;
  const arr = x.map(keKompleks);
  const duaPiPerN = (2.0 * Math.PI) / n;
  const hasil = new Array(n);

  for (let k = 0; k < n; k += 1) {
    let re = 0.0;
    let im = 0.0;
    for (let idxN = 0; idxN < n; idxN += 1) {
      const theta = duaPiPerN * k * idxN;
      const w = { re: Math.cos(theta), im: -Math.sin(theta) };
      const p = kaliKompleks(arr[idxN], w);
      re += p.re;
      im += p.im;
    }
    hasil[k] = { re, im };
  }
  return hasil;
}

/**
 * Menyusun ulang elemen vektor menurut permutasi bit-reversal r(n).
 * @param {Array<{re: number, im: number}>} arr
 * @returns {Array<{re: number, im: number}>}
 */
function bitReversalPermutation(arr) {
  const n = arr.length;
  const bits = Math.round(Math.log2(n));
  const hasil = new Array(n);
  for (let i = 0; i < n; i += 1) {
    let rev = 0;
    let tmp = i;
    for (let b = 0; b < bits; b += 1) {
      rev = (rev << 1) | (tmp & 1);
      tmp >>= 1;
    }
    hasil[rev] = { re: arr[i].re, im: arr[i].im };
  }
  return hasil;
}

/**
 * Menghitung Cooley-Tukey Radix-2 DIT FFT secara rekursif O(N log_2 N).
 * @param {Array<number|{re: number, im: number}>} x
 * @param {boolean} [pad=false]
 * @returns {Array<{re: number, im: number}>}
 */
function fftRadix2Recursive(x, pad = false) {
  const data = siapkanRadix2(x, pad);

  function rekursi(arr) {
    const n = arr.length;
    if (n === 1) {
      return arr;
    }
    const genapArr = [];
    const ganjilArr = [];
    for (let i = 0; i < n; i += 2) {
      genapArr.push(arr[i]);
      ganjilArr.push(arr[i + 1]);
    }
    const E = rekursi(genapArr);
    const O = rekursi(ganjilArr);
    const setengah = n / 2;
    const hasil = new Array(n);
    const duaPiPerN = (2.0 * Math.PI) / n;

    for (let k = 0; k < setengah; k += 1) {
      const theta = duaPiPerN * k;
      const twiddle = { re: Math.cos(theta), im: -Math.sin(theta) };
      const tVal = kaliKompleks(twiddle, O[k]);
      hasil[k] = { re: E[k].re + tVal.re, im: E[k].im + tVal.im };
      hasil[k + setengah] = { re: E[k].re - tVal.re, im: E[k].im - tVal.im };
    }
    return hasil;
  }

  return rekursi(data);
}

/**
 * Menghitung Cooley-Tukey Radix-2 DIT FFT secara iteratif butterfly in-place.
 * @param {Array<number|{re: number, im: number}>} x
 * @param {boolean} [pad=false]
 * @returns {Array<{re: number, im: number}>}
 */
function fftRadix2Iterative(x, pad = false) {
  const data = siapkanRadix2(x, pad);
  const n = data.length;
  const arr = bitReversalPermutation(data);

  for (let m = 2; m <= n; m <<= 1) {
    const setengah = m >> 1;
    const sudut = (-2.0 * Math.PI) / m;
    const wLangkah = { re: Math.cos(sudut), im: Math.sin(sudut) };

    for (let awal = 0; awal < n; awal += m) {
      let w = { re: 1.0, im: 0.0 };
      for (let k = 0; k < setengah; k += 1) {
        const u = arr[awal + k];
        const v = kaliKompleks(w, arr[awal + k + setengah]);
        arr[awal + k] = { re: u.re + v.re, im: u.im + v.im };
        arr[awal + k + setengah] = { re: u.re - v.re, im: u.im - v.im };
        w = kaliKompleks(w, wLangkah);
      }
    }
  }
  return arr;
}

/**
 * Menghitung Inverse FFT berbasis sifat konjugasi: x[n] = (1/N) * conj(FFT(conj(X))).
 * @param {Array<{re: number, im: number}>} X
 * @param {boolean} [pad=false]
 * @returns {Array<{re: number, im: number}>}
 */
function ifftRadix2(X, pad = false) {
  const data = siapkanRadix2(X, pad);
  const konjMasuk = data.map((z) => ({ re: z.re, im: -z.im }));
  const hasilFft = fftRadix2Iterative(konjMasuk, false);
  const n = hasilFft.length;
  return hasilFft.map((z) => ({ re: z.re / n, im: -z.im / n }));
}

/**
 * Menghilangkan noise sinyal menggunakan ambang rata-rata magnitudo spektrum FFT.
 * @param {number[]} sinyal
 * @param {number} [faktorGamma=1.5]
 * @param {"hard"|"soft"} [mode="hard"]
 * @returns {{sinyalBersih: number[], rataMagnitudo: number, ambangBatas: number, persenDihapus: number}}
 */
function denoiseSpektralFft(sinyal, faktorGamma = 1.5, mode = "hard") {
  if (!Array.isArray(sinyal) || sinyal.length === 0) {
    throw new Error("Sinyal masukan tidak boleh kosong.");
  }
  if (mode !== "hard" && mode !== "soft") {
    throw new Error("Mode thresholding harus 'hard' atau 'soft'.");
  }
  const panjangAsli = sinyal.length;
  const X = fftRadix2Iterative(sinyal, true);
  const n = X.length;

  let jumlahMag = 0.0;
  const mags = new Array(n);
  for (let k = 0; k < n; k += 1) {
    const m = Math.hypot(X[k].re, X[k].im);
    mags[k] = m;
    jumlahMag += m;
  }
  const rataMagnitudo = jumlahMag / n;
  const ambangBatas = faktorGamma * rataMagnitudo;

  let jumlahDihapus = 0;
  const xFilter = new Array(n);
  for (let k = 0; k < n; k += 1) {
    const m = mags[k];
    if (mode === "hard") {
      if (m >= ambangBatas) {
        xFilter[k] = X[k];
      } else {
        xFilter[k] = { re: 0.0, im: 0.0 };
        jumlahDihapus += 1;
      }
    } else if (m > ambangBatas) {
      const skala = (m - ambangBatas) / m;
      xFilter[k] = { re: X[k].re * skala, im: X[k].im * skala };
    } else {
      xFilter[k] = { re: 0.0, im: 0.0 };
      jumlahDihapus += 1;
    }
  }

  const xRek = ifftRadix2(xFilter, false);
  const sinyalBersih = xRek.slice(0, panjangAsli).map((z) => z.re);
  return {
    sinyalBersih,
    rataMagnitudo,
    ambangBatas,
    persenDihapus: (100.0 * jumlahDihapus) / n,
  };
}

/**
 * Menghitung Signal-to-Noise Ratio (SNR) dalam dB.
 * @param {number[]} ref
 * @param {number[]} uji
 * @returns {number}
 */
function hitungSnrDb(ref, uji) {
  let dayaSinyal = 0.0;
  let dayaGalat = 0.0;
  for (let i = 0; i < ref.length; i += 1) {
    dayaSinyal += ref[i] * ref[i];
    const diff = ref[i] - uji[i];
    dayaGalat += diff * diff;
  }
  return 10.0 * Math.log10(dayaSinyal / dayaGalat);
}

/**
 * Memverifikasi kekekalan energi Teorema Parseval.
 * @param {Array<number|{re: number, im: number}>} x
 * @param {Array<{re: number, im: number}>} X
 * @param {number} [tol=1e-9]
 * @returns {{energiWaktu: number, energiFrekuensi: number, selisihAbsolut: number, valid: boolean}}
 */
function verifikasiParseval(x, X, tol = 1e-9) {
  const n = x.length;
  let energiWaktu = 0.0;
  let energiFrekuensi = 0.0;
  for (let i = 0; i < n; i += 1) {
    const zt = keKompleks(x[i]);
    const zf = keKompleks(X[i]);
    energiWaktu += zt.re * zt.re + zt.im * zt.im;
    energiFrekuensi += zf.re * zf.re + zf.im * zf.im;
  }
  energiFrekuensi /= n;
  const selisihAbsolut = Math.abs(energiWaktu - energiFrekuensi);
  return {
    energiWaktu,
    energiFrekuensi,
    selisihAbsolut,
    valid: selisihAbsolut <= tol * Math.max(1.0, energiWaktu),
  };
}

module.exports = {
  isPowerOfTwo,
  nextPowerOfTwo,
  bitReversalPermutation,
  dftNaive,
  fftRadix2Recursive,
  fftRadix2Iterative,
  ifftRadix2,
  denoiseSpektralFft,
  hitungSnrDb,
  verifikasiParseval,
};
