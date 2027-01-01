/**
 * Pengujian Mandiri untuk Library Short-Time Fourier Transform (STFT) - JavaScript.
 *
 * Memverifikasi sifat jendela Hamming/Hann, akurasi Cooley-Tukey Radix-2 FFT vs DFT,
 * lokalisasi waktu-frekuensi pada sinyal non-stasioner 2-segmen (200 Hz -> 600 Hz),
 * rekonstruksi sempurna STFT -> ISTFT (< 1e-10), estimasi f0 sub-bin, dan validasi input.
 */

"use strict";

const assert = require("assert");
const path = require("path");

const stftLib = require(path.join(
  __dirname,
  "LIBRARY - (Short-Time Fourier Transform) Math Library.js"
));

/**
 * Memastikan dua nilai numerik berada dalam batas toleransi absolut.
 */
function assertClose(actual, expected, tol, message) {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${message}: aktual=${actual}, harapan=${expected}, selisih=${Math.abs(actual - expected)}`
  );
}

/**
 * Menjalankan seluruh rangkaian verifikasi unit JavaScript STFT.
 */
function runTests() {
  // 1. Verifikasi fungsi jendela Hamming & Hann
  const m = 65;
  const wHam = stftLib.hammingWindow(m);
  const wHan = stftLib.hannWindow(m);
  assertClose(wHam[0], 0.08, 1e-12, "Ujung kiri Hamming");
  assertClose(wHam[m - 1], 0.08, 1e-12, "Ujung kanan Hamming");
  assertClose(wHam[32], 1.0, 1e-12, "Puncak tengah Hamming");
  assertClose(wHan[0], 0.0, 1e-12, "Ujung kiri Hann");
  assertClose(wHan[m - 1], 0.0, 1e-12, "Ujung kanan Hann");
  assertClose(wHan[32], 1.0, 1e-12, "Puncak tengah Hann");
  for (let i = 0; i < m; i++) {
    assertClose(wHam[i], wHam[m - 1 - i], 1e-14, `Simetri Hamming indeks ${i}`);
    assertClose(wHan[i], wHan[m - 1 - i], 1e-14, `Simetri Hann indeks ${i}`);
  }

  // 2. Verifikasi Radix-2 FFT & IFFT terhadap DFT langsung
  const nFftTest = 64;
  const sample = new Float64Array(nFftTest);
  for (let n = 0; n < nFftTest; n++) {
    sample[n] = Math.sin((2.0 * Math.PI * 5 * n) / nFftTest) + 0.5 * Math.cos((2.0 * Math.PI * 13 * n) / nFftTest);
  }
  const dftRes = stftLib.dftDirect(sample);
  const fftRes = stftLib.fftRadix2(sample);
  for (let k = 0; k < nFftTest; k++) {
    assertClose(fftRes.re[k], dftRes.re[k], 1e-11, `FFT Re[${k}] vs DFT`);
    assertClose(fftRes.im[k], dftRes.im[k], 1e-11, `FFT Im[${k}] vs DFT`);
  }
  const ifftRes = stftLib.ifftRadix2(fftRes.re, fftRes.im);
  for (let n = 0; n < nFftTest; n++) {
    assertClose(ifftRes.re[n], sample[n], 1e-12, `IFFT rekonstruksi[${n}]`);
  }

  // 3. Verifikasi deteksi frekuensi non-stasioner 2-segmen (200 Hz -> 600 Hz)
  const fs = 4096.0;
  const totalSamples = 4096;
  const sig = new Float64Array(totalSamples);
  for (let n = 0; n < totalSamples; n++) {
    const t = n / fs;
    sig[n] = t < 0.5 ? Math.sin(2.0 * Math.PI * 200.0 * t) : Math.sin(2.0 * Math.PI * 600.0 * t);
  }
  const stftOut = stftLib.stft(sig, fs, 256, 64, "hamming", 1024);
  let checkedEarly = 0;
  let checkedLate = 0;
  for (let mIdx = 0; mIdx < stftOut.times.length; mIdx++) {
    const tm = stftOut.times[mIdx];
    const magArr = stftOut.magnitude[mIdx];
    let peakK = 0;
    for (let k = 1; k < magArr.length; k++) {
      if (magArr[k] > magArr[peakK]) peakK = k;
    }
    const domFreq = stftOut.freqs[peakK];
    if (tm >= 0.08 && tm <= 0.40) {
      assertClose(domFreq, 200.0, 6.0, `Frekuensi awal t=${tm.toFixed(3)}s`);
      checkedEarly++;
    } else if (tm >= 0.60 && tm <= 0.92) {
      assertClose(domFreq, 600.0, 6.0, `Frekuensi akhir t=${tm.toFixed(3)}s`);
      checkedLate++;
    }
  }
  assert.ok(checkedEarly > 5 && checkedLate > 5, "Jumlah frame uji terlalu sedikit");

  // 4. Verifikasi rekonstruksi sempurna STFT -> ISTFT pada interior (< 1e-10)
  const rec = stftLib.istft(stftOut, 256, 64, "hamming", totalSamples);
  let maxInteriorErr = 0.0;
  for (let n = 256; n < totalSamples - 256; n++) {
    const err = Math.abs(rec[n] - sig[n]);
    if (err > maxInteriorErr) maxInteriorErr = err;
  }
  assert.ok(maxInteriorErr < 1e-10, `Galat rekonstruksi ISTFT terlalu besar: ${maxInteriorErr}`);

  // 5. Verifikasi estimasi f0 sub-bin & pemetaan nada
  const fsTone = 16000.0;
  const sigTone = new Float64Array(16000);
  const fTarget = 470.53;
  for (let n = 0; n < sigTone.length; n++) {
    const t = n / fsTone;
    const env = (1.0 - Math.exp(-t / 0.004)) * Math.exp(-t / 0.25);
    sigTone[n] = env * Math.sin(2.0 * Math.PI * fTarget * t);
  }
  const f0Res = stftLib.estimateFundamentalFrequency(sigTone, fsTone, 2048, 512, "hamming", 8192);
  assertClose(f0Res.f0Hz, fTarget, 0.25, "Estimasi frekuensi dasar sub-bin");
  assert.strictEqual(stftLib.frequencyToNote(440.0).note, "A4");
  assert.strictEqual(stftLib.frequencyToNote(466.16).note, "A#4");

  // 6. Verifikasi validasi input
  assert.throws(() => stftLib.stft(sig, fs, 256, 0), /hopSize/);
  assert.throws(() => stftLib.stft(sig, fs, 8192, 64), /frameLength/);
  assert.throws(() => stftLib.fftRadix2(new Float64Array(100)), /pangkat dua/);

  console.log(
    `[PASS] JavaScript STFT Math Library | Max ISTFT interior err = ${maxInteriorErr.toExponential(2)} | f0 est = ${f0Res.f0Hz.toFixed(2)} Hz`
  );
}

runTests();
