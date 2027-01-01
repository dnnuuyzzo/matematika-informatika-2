/**
 * Library Matematis Mandiri untuk Short-Time Fourier Transform (STFT) - JavaScript.
 *
 * Implementasi penuh dari nol tanpa pustaka eksternal, mencakup:
 * - Fungsi jendela Hamming, Hann, dan Rectangular
 * - DFT langsung serta algoritma Cooley-Tukey Radix-2 FFT & IFFT
 * - Frame blocking dengan overlap (hop size)
 * - Forward Discrete STFT satu sisi & Inverse STFT Weighted Overlap-Add
 * - Spektrogram daya/desibel & estimasi frekuensi dasar (f0) sub-bin
 *
 * RUMUS MATEMATIS:
 *   Hamming : w[n] = 0.54 - 0.46 * cos(2 * pi * n / (M - 1))
 *   Hann    : w[n] = 0.5 * (1 - cos(2 * pi * n / (M - 1)))
 *   STFT    : X[m, k] = sum_{n=0}^{M-1} x[m*H + n] * w[n] * exp(-i * 2*pi*k*n / N_fft)
 *   ISTFT   : x_hat[n] = (sum_m w[n - m*H] * Re(IFFT(X[m,.]))[n - m*H]) / (sum_m w^2[n - m*H])
 *   Sumbu   : f_k = k * f_s / N_fft,  t_m = (m*H + M/2) / f_s
 */

"use strict";

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

/**
 * Memeriksa apakah bilangan bulat positif n adalah pangkat dua (2^p).
 * @param {number} n
 * @returns {boolean}
 */
function isPowerOfTwo(n) {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

/**
 * Menghitung bilangan pangkat dua terkecil >= n.
 * @param {number} n
 * @returns {number}
 */
function nextPowerOfTwo(n) {
  if (!Number.isInteger(n) || n < 1) {
    throw new Error(`Nilai n harus bilangan bulat >= 1, diterima: ${n}`);
  }
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/**
 * Membangun fungsi jendela Hamming: w[n] = 0.54 - 0.46 * cos(2*pi*n / (M - 1)).
 * @param {number} length
 * @returns {Float64Array}
 */
function hammingWindow(length) {
  if (!Number.isInteger(length) || length < 1) {
    throw new Error(`Panjang jendela harus >= 1, diterima: ${length}`);
  }
  const w = new Float64Array(length);
  if (length === 1) {
    w[0] = 1.0;
    return w;
  }
  const denom = length - 1;
  for (let n = 0; n < length; n++) {
    w[n] = 0.54 - 0.46 * Math.cos((2.0 * Math.PI * n) / denom);
  }
  return w;
}

/**
 * Membangun fungsi jendela Hann: w[n] = 0.5 * (1 - cos(2*pi*n / (M - 1))).
 * @param {number} length
 * @returns {Float64Array}
 */
function hannWindow(length) {
  if (!Number.isInteger(length) || length < 1) {
    throw new Error(`Panjang jendela harus >= 1, diterima: ${length}`);
  }
  const w = new Float64Array(length);
  if (length === 1) {
    w[0] = 1.0;
    return w;
  }
  const denom = length - 1;
  for (let n = 0; n < length; n++) {
    w[n] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / denom));
  }
  return w;
}

/**
 * Membangun fungsi jendela Rectangular: w[n] = 1.
 * @param {number} length
 * @returns {Float64Array}
 */
function rectangularWindow(length) {
  if (!Number.isInteger(length) || length < 1) {
    throw new Error(`Panjang jendela harus >= 1, diterima: ${length}`);
  }
  const w = new Float64Array(length);
  w.fill(1.0);
  return w;
}

/**
 * Memilih fungsi jendela berdasarkan nama ('hamming', 'hann', 'rectangular').
 * @param {string} windowType
 * @param {number} length
 * @returns {Float64Array}
 */
function getWindow(windowType, length) {
  const key = String(windowType).trim().toLowerCase();
  if (key === "hamming") return hammingWindow(length);
  if (key === "hann" || key === "hanning") return hannWindow(length);
  if (key === "rectangular" || key === "rect" || key === "boxcar") return rectangularWindow(length);
  throw new Error(`Jenis jendela '${windowType}' tidak dikenali.`);
}

/**
 * Menghitung Discrete Fourier Transform (DFT) langsung O(N^2) untuk verifikasi.
 * RUMUS MATEMATIS: X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2*pi*k*n / N)
 * @param {ArrayLike<number>} x
 * @returns {{ re: Float64Array, im: Float64Array }}
 */
function dftDirect(x) {
  const nLen = x.length;
  if (nLen === 0) throw new Error("Sinyal masukan DFT tidak boleh kosong.");
  const re = new Float64Array(nLen);
  const im = new Float64Array(nLen);
  for (let k = 0; k < nLen; k++) {
    let sumRe = 0.0;
    let sumIm = 0.0;
    for (let n = 0; n < nLen; n++) {
      const angle = (-2.0 * Math.PI * k * n) / nLen;
      sumRe += x[n] * Math.cos(angle);
      sumIm += x[n] * Math.sin(angle);
    }
    re[k] = sumRe;
    im[k] = sumIm;
  }
  return { re, im };
}

/**
 * Inti algoritma Cooley-Tukey Radix-2 FFT / IFFT (in-place pada salinan array).
 * RUMUS MATEMATIS:
 *   W_s^r = exp(sign * i * 2*pi*r / s)
 *   U = E + W*O,  V = E - W*O
 * @param {ArrayLike<number>} realIn
 * @param {ArrayLike<number>|null} imagIn
 * @param {boolean} inverse
 * @returns {{ re: Float64Array, im: Float64Array }}
 */
function cooleyTukeyRadix2(realIn, imagIn = null, inverse = false) {
  const n = realIn.length;
  if (!isPowerOfTwo(n)) {
    throw new Error(`Panjang Radix-2 FFT harus pangkat dua, diterima: ${n}`);
  }
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    re[i] = realIn[i];
    im[i] = imagIn ? imagIn[i] : 0.0;
  }

  // Permutasi bit-reversal
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tmpR = re[i];
      re[i] = re[j];
      re[j] = tmpR;
      const tmpI = im[i];
      im[i] = im[j];
      im[j] = tmpI;
    }
  }

  const sign = inverse ? 1.0 : -1.0;
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const theta = (sign * 2.0 * Math.PI) / size;
    const wStepRe = Math.cos(theta);
    const wStepIm = Math.sin(theta);

    for (let start = 0; start < n; start += size) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let r = 0; r < half; r++) {
        const idxEven = start + r;
        const idxOdd = idxEven + half;
        const tRe = wRe * re[idxOdd] - wIm * im[idxOdd];
        const tIm = wRe * im[idxOdd] + wIm * re[idxOdd];

        re[idxOdd] = re[idxEven] - tRe;
        im[idxOdd] = im[idxEven] - tIm;
        re[idxEven] = re[idxEven] + tRe;
        im[idxEven] = im[idxEven] + tIm;

        const nextWRe = wRe * wStepRe - wIm * wStepIm;
        wIm = wRe * wStepIm + wIm * wStepRe;
        wRe = nextWRe;
      }
    }
  }

  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
  return { re, im };
}

/**
 * Menghitung Radix-2 FFT maju.
 */
function fftRadix2(realIn, imagIn = null) {
  return cooleyTukeyRadix2(realIn, imagIn, false);
}

/**
 * Menghitung Radix-2 IFFT invers.
 */
function ifftRadix2(realIn, imagIn = null) {
  return cooleyTukeyRadix2(realIn, imagIn, true);
}

/**
 * Memotong sinyal 1D menjadi K = floor((L - M) / H) + 1 frame berukuran M.
 * @param {ArrayLike<number>} signal
 * @param {number} frameLength
 * @param {number} hopSize
 * @returns {Float64Array[]}
 */
function frameBlocking(signal, frameLength, hopSize) {
  if (!signal || signal.length === 0) {
    throw new Error("Sinyal masukan tidak boleh kosong.");
  }
  if (!Number.isInteger(frameLength) || frameLength < 2) {
    throw new Error(`frameLength harus bilangan bulat >= 2, diterima: ${frameLength}`);
  }
  if (!Number.isInteger(hopSize) || hopSize <= 0) {
    throw new Error(`hopSize harus bilangan bulat > 0, diterima: ${hopSize}`);
  }
  if (frameLength > signal.length) {
    throw new Error(
      `frameLength (${frameLength}) tidak boleh melebihi panjang sinyal (${signal.length}).`
    );
  }
  const numFrames = Math.floor((signal.length - frameLength) / hopSize) + 1;
  const frames = new Array(numFrames);
  for (let m = 0; m < numFrames; m++) {
    const start = m * hopSize;
    const frame = new Float64Array(frameLength);
    for (let n = 0; n < frameLength; n++) {
      frame[n] = signal[start + n];
    }
    frames[m] = frame;
  }
  return frames;
}

/**
 * Menghitung Forward Discrete STFT satu sisi dari sinyal 1D.
 *
 * RUMUS MATEMATIS:
 *   X[m, k] = sum_{n=0}^{M-1} x[m*H + n] * w[n] * exp(-i * 2*pi*k*n / N_fft)
 *   f_k     = k * (fs / N_fft),   t_m = (m*H + M/2) / fs
 *
 * @param {ArrayLike<number>} signal
 * @param {number} fs
 * @param {number} frameLength
 * @param {number} hopSize
 * @param {string} windowType
 * @param {number|null} nFft
 * @returns {object} Objek berisi freqs, times, real, imag, magnitude, power, db, nFft
 */
function stft(signal, fs, frameLength = 512, hopSize = 128, windowType = "hamming", nFft = null) {
  if (!(fs > 0)) throw new Error(`Frekuensi cuplik fs harus > 0, diterima: ${fs}`);
  const frames = frameBlocking(signal, frameLength, hopSize);
  const nFftVal = nFft === null ? nextPowerOfTwo(frameLength) : nFft;
  if (nFftVal < frameLength || !isPowerOfTwo(nFftVal)) {
    throw new Error(`nFft harus pangkat dua >= frameLength, diterima: ${nFftVal}`);
  }

  const win = getWindow(windowType, frameLength);
  const nBins = (nFftVal >> 1) + 1;
  const numFrames = frames.length;

  const freqs = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) freqs[k] = (k * fs) / nFftVal;

  const times = new Float64Array(numFrames);
  const real = new Array(numFrames);
  const imag = new Array(numFrames);
  const magnitude = new Array(numFrames);
  const power = new Array(numFrames);
  const db = new Array(numFrames);

  const buf = new Float64Array(nFftVal);
  for (let m = 0; m < numFrames; m++) {
    times[m] = (m * hopSize + frameLength / 2.0) / fs;
    buf.fill(0.0);
    const frame = frames[m];
    for (let n = 0; n < frameLength; n++) {
      buf[n] = frame[n] * win[n];
    }
    const spec = fftRadix2(buf);
    const rArr = new Float64Array(nBins);
    const iArr = new Float64Array(nBins);
    const mArr = new Float64Array(nBins);
    const pArr = new Float64Array(nBins);
    const dArr = new Float64Array(nBins);
    for (let k = 0; k < nBins; k++) {
      const rv = spec.re[k];
      const iv = spec.im[k];
      const pVal = rv * rv + iv * iv;
      const mVal = Math.sqrt(pVal);
      rArr[k] = rv;
      iArr[k] = iv;
      mArr[k] = mVal;
      pArr[k] = pVal;
      dArr[k] = 20.0 * Math.log10(mVal + 1e-12);
    }
    real[m] = rArr;
    imag[m] = iArr;
    magnitude[m] = mArr;
    power[m] = pArr;
    db[m] = dArr;
  }

  return { freqs, times, real, imag, magnitude, power, db, nFft: nFftVal };
}

/**
 * Merekonstruksi sinyal domain waktu dari hasil STFT (Weighted Overlap-Add).
 *
 * RUMUS MATEMATIS:
 *   x_hat[n] = (sum_m w[n - m*H] * Re(IFFT(X[m,.]))[n - m*H]) / (sum_m w^2[n - m*H])
 *
 * @param {object} stftRes
 * @param {number} frameLength
 * @param {number} hopSize
 * @param {string} windowType
 * @param {number|null} originalLength
 * @returns {Float64Array}
 */
function istft(stftRes, frameLength, hopSize, windowType = "hamming", originalLength = null) {
  const numFrames = stftRes.real.length;
  const nBins = stftRes.real[0].length;
  const nFftVal = 2 * (nBins - 1);
  const win = getWindow(windowType, frameLength);

  const outLen = (numFrames - 1) * hopSize + frameLength;
  const num = new Float64Array(outLen);
  const den = new Float64Array(outLen);
  const fullRe = new Float64Array(nFftVal);
  const fullIm = new Float64Array(nFftVal);

  for (let m = 0; m < numFrames; m++) {
    const rFrame = stftRes.real[m];
    const iFrame = stftRes.imag[m];
    for (let k = 0; k < nBins; k++) {
      fullRe[k] = rFrame[k];
      fullIm[k] = iFrame[k];
    }
    for (let k = 1; k < nBins - 1; k++) {
      fullRe[nFftVal - k] = rFrame[k];
      fullIm[nFftVal - k] = -iFrame[k];
    }
    const timeRec = ifftRadix2(fullRe, fullIm).re;
    const start = m * hopSize;
    for (let n = 0; n < frameLength; n++) {
      num[start + n] += timeRec[n] * win[n];
      den[start + n] += win[n] * win[n];
    }
  }

  const finalLen = originalLength !== null ? originalLength : outLen;
  const output = new Float64Array(finalLen);
  const copyLen = Math.min(finalLen, outLen);
  for (let i = 0; i < copyLen; i++) {
    output[i] = den[i] > 1e-12 ? num[i] / den[i] : 0.0;
  }
  return output;
}

/**
 * Mengestimasi frekuensi dasar (f0) pada frame berenergi puncak dengan
 * interpolasi parabola sub-bin pada spektrum log-magnitudo.
 */
function estimateFundamentalFrequency(
  signal,
  fs,
  frameLength = 2048,
  hopSize = 512,
  windowType = "hamming",
  nFft = null,
  fMin = 50.0,
  fMax = null
) {
  const res = stft(signal, fs, frameLength, hopSize, windowType, nFft);
  const numFrames = res.magnitude.length;
  let peakFrameIdx = 0;
  let maxEnergy = -1.0;

  for (let m = 0; m < numFrames; m++) {
    let energy = 0.0;
    const pArr = res.power[m];
    for (let k = 0; k < pArr.length; k++) energy += pArr[k];
    if (energy > maxEnergy) {
      maxEnergy = energy;
      peakFrameIdx = m;
    }
  }

  const peakSpec = res.magnitude[peakFrameIdx];
  const upper = fMax === null ? fs / 2.0 : fMax;
  let peakBin = -1;
  let maxMag = -1.0;
  for (let k = 0; k < res.freqs.length; k++) {
    if (res.freqs[k] >= fMin && res.freqs[k] <= upper && peakSpec[k] > maxMag) {
      maxMag = peakSpec[k];
      peakBin = k;
    }
  }

  let refinedBin = peakBin;
  if (peakBin > 0 && peakBin < peakSpec.length - 1) {
    const alpha = Math.log(peakSpec[peakBin - 1] + 1e-12);
    const beta = Math.log(peakSpec[peakBin] + 1e-12);
    const gamma = Math.log(peakSpec[peakBin + 1] + 1e-12);
    const denom = alpha - 2.0 * beta + gamma;
    if (Math.abs(denom) > 1e-15) {
      const delta = Math.max(-0.5, Math.min(0.5, (0.5 * (alpha - gamma)) / denom));
      refinedBin = peakBin + delta;
    }
  }

  const f0Hz = (refinedBin * fs) / res.nFft;
  return {
    f0Hz,
    peakFrameIdx,
    peakTimeS: res.times[peakFrameIdx],
    stftResult: res,
  };
}

/**
 * Memetakan frekuensi (Hz) ke notasi nada standar musik (A4 = 440 Hz).
 */
function frequencyToNote(freqHz, a4Hz = 440.0) {
  if (!(freqHz > 0)) throw new Error(`Frekuensi harus > 0 Hz, diterima: ${freqHz}`);
  const midiFloat = 69.0 + 12.0 * Math.log2(freqHz / a4Hz);
  const midiInt = Math.round(midiFloat);
  const noteName = NOTE_NAMES[((midiInt % 12) + 12) % 12];
  const octave = Math.floor(midiInt / 12) - 1;
  const standardFreqHz = a4Hz * Math.pow(2.0, (midiInt - 69) / 12.0);
  const centsDeviation = 1200.0 * Math.log2(freqHz / standardFreqHz);
  return { note: `${noteName}${octave}`, midi: midiInt, standardFreqHz, centsDeviation };
}

/**
 * Menghitung persentase galat dan persentase akurasi frekuensi.
 */
function calculateFrequencyError(measuredHz, referenceHz) {
  if (!(referenceHz > 0)) throw new Error("Frekuensi referensi harus > 0 Hz.");
  const errorPct = (Math.abs(measuredHz - referenceHz) / referenceHz) * 100.0;
  return { errorPct, accuracyPct: 100.0 - errorPct };
}

module.exports = {
  isPowerOfTwo,
  nextPowerOfTwo,
  hammingWindow,
  hannWindow,
  rectangularWindow,
  getWindow,
  dftDirect,
  fftRadix2,
  ifftRadix2,
  frameBlocking,
  stft,
  istft,
  estimateFundamentalFrequency,
  frequencyToNote,
  calculateFrequencyError,
};
