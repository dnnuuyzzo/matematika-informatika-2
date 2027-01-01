/**
 * Library Matematis Mandiri untuk Discrete Fourier Transform (DFT) - Node.js.
 *
 * Modul ini mengimplementasikan Forward DFT, Inverse DFT (IDFT), pemetaan
 * frekuensi diskrit, spektrum magnitudo, spektrum amplitudo satu sisi,
 * spektrum energi ternormalisasi, spektrum fase, verifikasi Teorema Parseval,
 * dan verifikasi simetri konjugat dari definisi matematis murni.
 *
 * RUMUS MATEMATIS:
 * 1. Forward DFT:
 *    X[k] = sum_{n=0}^{N-1} x[n] * [cos(2*pi*k*n / N) - i*sin(2*pi*k*n / N)]
 * 2. Inverse DFT (IDFT):
 *    x[n] = (1 / N) * sum_{k=0}^{N-1} X[k] * [cos(2*pi*k*n / N) + i*sin(2*pi*k*n / N)]
 * 3. Frekuensi bin & Nyquist:
 *    f_k = k * (f_s / N),  Delta_f = f_s / N,  f_Nyq = f_s / 2
 * 4. Spektrum fase:
 *    phi[k] = atan2(Im(X[k]), Re(X[k]))
 * 5. Teorema Parseval:
 *    sum_{n=0}^{N-1} |x[n]|^2 = (1 / N) * sum_{k=0}^{N-1} |X[k]|^2
 * 6. Simetri konjugat (sinyal riil):
 *    X[N - k] = conj(X[k])
 */

"use strict";

/**
 * Mengonversi nilai riil atau objek kompleks {re, im} ke format kompleks baku.
 * @param {number|{re: number, im: number}} nilai
 * @returns {{re: number, im: number}}
 */
function keKompleks(nilai) {
  if (typeof nilai === "number") {
    return { re: nilai, im: 0.0 };
  }
  if (nilai && typeof nilai.re === "number" && typeof nilai.im === "number") {
    return { re: nilai.re, im: nilai.im };
  }
  throw new TypeError("Elemen sinyal harus berupa angka riil atau objek {re, im}.");
}

/**
 * Menghitung magnitudo bilangan kompleks |z| = sqrt(re^2 + im^2).
 * @param {{re: number, im: number}} z
 * @returns {number}
 */
function absKompleks(z) {
  return Math.hypot(z.re, z.im);
}

/**
 * Menghitung Forward Discrete Fourier Transform (DFT) secara langsung O(N^2).
 *
 * RUMUS MATEMATIS:
 *   X[k] = sum_{n=0}^{N-1} x[n] * [cos(2*pi*k*n / N) - i*sin(2*pi*k*n / N)]
 *
 * @param {Array<number|{re: number, im: number}>} x Deret domain waktu.
 * @returns {Array<{re: number, im: number}>} Koefisien Fourier kompleks.
 */
function dftManual(x) {
  if (!Array.isArray(x) || x.length === 0) {
    throw new Error("Deret masukan x tidak boleh kosong.");
  }
  const n = x.length;
  const xKompleks = x.map(keKompleks);
  const duaPiPerN = (2.0 * Math.PI) / n;
  const hasil = new Array(n);

  for (let k = 0; k < n; k += 1) {
    let jumlahRe = 0.0;
    let jumlahIm = 0.0;
    const sudutDasar = duaPiPerN * k;
    for (let idxN = 0; idxN < n; idxN += 1) {
      const theta = sudutDasar * idxN;
      const cosT = Math.cos(theta);
      const sinT = -Math.sin(theta);
      const xn = xKompleks[idxN];
      jumlahRe += xn.re * cosT - xn.im * sinT;
      jumlahIm += xn.re * sinT + xn.im * cosT;
    }
    hasil[k] = { re: jumlahRe, im: jumlahIm };
  }
  return hasil;
}

/**
 * Menghitung Inverse Discrete Fourier Transform (IDFT) secara langsung O(N^2).
 *
 * RUMUS MATEMATIS:
 *   x[n] = (1 / N) * sum_{k=0}^{N-1} X[k] * [cos(2*pi*k*n / N) + i*sin(2*pi*k*n / N)]
 *
 * @param {Array<number|{re: number, im: number}>} X Koefisien domain frekuensi.
 * @returns {Array<{re: number, im: number}>} Sinyal rekonstruksi domain waktu.
 */
function idftManual(X) {
  if (!Array.isArray(X) || X.length === 0) {
    throw new Error("Deret koefisien X tidak boleh kosong.");
  }
  const n = X.length;
  const xFreq = X.map(keKompleks);
  const duaPiPerN = (2.0 * Math.PI) / n;
  const hasil = new Array(n);

  for (let idxN = 0; idxN < n; idxN += 1) {
    let jumlahRe = 0.0;
    let jumlahIm = 0.0;
    const sudutDasar = duaPiPerN * idxN;
    for (let k = 0; k < n; k += 1) {
      const theta = sudutDasar * k;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);
      const xk = xFreq[k];
      jumlahRe += xk.re * cosT - xk.im * sinT;
      jumlahIm += xk.re * sinT + xk.im * cosT;
    }
    hasil[idxN] = { re: jumlahRe / n, im: jumlahIm / n };
  }
  return hasil;
}

/**
 * Memetakan indeks bin k menjadi frekuensi diskrit f_k = k * fs / N.
 * @param {number} n Jumlah sampel.
 * @param {number} fs Frekuensi sampling (Hz).
 * @param {boolean} [satuSisi=true] Jika true, mengembalikan bin 0..floor(N/2).
 * @returns {number[]}
 */
function binFrekuensi(n, fs, satuSisi = true) {
  if (n <= 0 || fs <= 0) {
    throw new Error("Nilai n dan fs harus lebih besar dari 0.");
  }
  const batas = satuSisi ? Math.floor(n / 2) + 1 : n;
  const df = fs / n;
  const freqs = new Array(batas);
  for (let k = 0; k < batas; k += 1) {
    freqs[k] = k * df;
  }
  return freqs;
}

/**
 * Menghitung spektrum magnitudo |X[k]|.
 * @param {Array<{re: number, im: number}>} X
 * @param {boolean} [satuSisi=true]
 * @returns {number[]}
 */
function spektrumMagnitudo(X, satuSisi = true) {
  if (!Array.isArray(X) || X.length === 0) {
    throw new Error("Deret koefisien X tidak boleh kosong.");
  }
  const batas = satuSisi ? Math.floor(X.length / 2) + 1 : X.length;
  const mag = new Array(batas);
  for (let k = 0; k < batas; k += 1) {
    mag[k] = absKompleks(keKompleks(X[k]));
  }
  return mag;
}

/**
 * Menghitung spektrum amplitudo satu sisi untuk sinyal riil.
 *
 * RUMUS MATEMATIS:
 *   A[0] = |X[0]| / N,  A[k] = 2*|X[k]| / N (0 < k < N/2),  A[N/2] = |X[N/2]| / N
 *
 * @param {Array<{re: number, im: number}>} X
 * @returns {number[]}
 */
function spektrumAmplitudo(X) {
  const n = X.length;
  const mag = spektrumMagnitudo(X, true);
  const amp = mag.map((m) => (2.0 * m) / n);
  amp[0] = mag[0] / n;
  if (n % 2 === 0 && amp.length > 1) {
    amp[amp.length - 1] = mag[mag.length - 1] / n;
  }
  return amp;
}

/**
 * Menghitung spektrum fase phi[k] = atan2(Im(X[k]), Re(X[k])) dalam radian.
 * @param {Array<{re: number, im: number}>} X
 * @param {boolean} [satuSisi=true]
 * @param {number} [ambangMagnitudo=0.0]
 * @returns {number[]}
 */
function spektrumFase(X, satuSisi = true, ambangMagnitudo = 0.0) {
  if (!Array.isArray(X) || X.length === 0) {
    throw new Error("Deret koefisien X tidak boleh kosong.");
  }
  const batas = satuSisi ? Math.floor(X.length / 2) + 1 : X.length;
  const fase = new Array(batas);
  for (let k = 0; k < batas; k += 1) {
    const z = keKompleks(X[k]);
    fase[k] = absKompleks(z) >= ambangMagnitudo ? Math.atan2(z.im, z.re) : 0.0;
  }
  return fase;
}

/**
 * Memverifikasi Teorema Parseval: sum |x[n]|^2 == (1/N) * sum |X[k]|^2.
 * @param {Array<number|{re: number, im: number}>} x
 * @param {Array<{re: number, im: number}>} X
 * @param {number} [tol=1e-9]
 * @returns {{energiWaktu: number, energiFrekuensi: number, selisihAbsolut: number, valid: boolean}}
 */
function verifikasiParseval(x, X, tol = 1e-9) {
  if (!Array.isArray(x) || !Array.isArray(X) || x.length === 0 || x.length !== X.length) {
    throw new Error("Panjang x dan X harus sama dan tidak kosong.");
  }
  const n = x.length;
  let energiWaktu = 0.0;
  let energiFrekuensi = 0.0;
  for (let i = 0; i < n; i += 1) {
    const mWaktu = absKompleks(keKompleks(x[i]));
    const mFreq = absKompleks(keKompleks(X[i]));
    energiWaktu += mWaktu * mWaktu;
    energiFrekuensi += mFreq * mFreq;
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

/**
 * Memverifikasi sifat simetri konjugat X[N - k] == conj(X[k]) untuk sinyal riil.
 * @param {Array<{re: number, im: number}>} X
 * @param {number} [tol=1e-9]
 * @returns {{galatMaksimum: number, valid: boolean}}
 */
function verifikasiSimetriKonjugat(X, tol = 1e-9) {
  if (!Array.isArray(X) || X.length === 0) {
    throw new Error("Deret koefisien X tidak boleh kosong.");
  }
  const n = X.length;
  const batas = Math.floor((n - 1) / 2);
  let galatMaksimum = 0.0;
  for (let k = 1; k <= batas; k += 1) {
    const a = keKompleks(X[n - k]);
    const b = keKompleks(X[k]);
    const selisih = Math.hypot(a.re - b.re, a.im + b.im);
    if (selisih > galatMaksimum) {
      galatMaksimum = selisih;
    }
  }
  return { galatMaksimum, valid: galatMaksimum <= tol };
}

/**
 * Menemukan frekuensi dominan dari spektrum amplitudo satu sisi (mengabaikan f < fMin).
 * @param {number[]} freqs
 * @param {number[]} amps
 * @param {number} [fMin=1.0]
 * @returns {{bin: number, frekuensiHz: number, amplitudo: number}}
 */
function frekuensiDominan(freqs, amps, fMin = 1.0) {
  let binTerbaik = 0;
  let ampTerbaik = -1.0;
  for (let k = 0; k < freqs.length; k += 1) {
    if (freqs[k] >= fMin && amps[k] > ampTerbaik) {
      ampTerbaik = amps[k];
      binTerbaik = k;
    }
  }
  return {
    bin: binTerbaik,
    frekuensiHz: freqs[binTerbaik],
    amplitudo: ampTerbaik < 0 ? 0.0 : ampTerbaik,
  };
}

module.exports = {
  absKompleks,
  dftManual,
  idftManual,
  binFrekuensi,
  spektrumMagnitudo,
  spektrumAmplitudo,
  spektrumFase,
  verifikasiParseval,
  verifikasiSimetriKonjugat,
  frekuensiDominan,
};
