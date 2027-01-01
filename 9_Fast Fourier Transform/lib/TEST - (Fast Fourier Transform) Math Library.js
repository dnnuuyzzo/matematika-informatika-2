/**
 * Unit Test untuk Library Matematis Mandiri Fast Fourier Transform (FFT) - Node.js.
 *
 * Memverifikasi kesetaraan FFT rekursif, FFT iteratif, dan DFT naive O(N^2),
 * rekonstruksi sempurna IFFT, kekekalan energi Parseval, peningkatan SNR pada
 * penghilangan noise spektral, serta validasi panjang bukan pangkat dua.
 *
 * RUMUS MATEMATIS YANG DIVERIFIKASI:
 * - X[k] = E[k] + W_N^k * O[k],   X[k + N/2] = E[k] - W_N^k * O[k]
 * - x[n] = (1 / N) * conj(FFT(conj(X[k])))
 * - sum |x[n]|^2 == (1 / N) * sum |X[k]|^2
 */

"use strict";

const assert = require("assert");
const path = require("path");
const fft = require(path.join(
  __dirname,
  "LIBRARY - (Fast Fourier Transform) Math Library.js"
));

/**
 * Menjalankan satu kasus uji dan mencetak status kelulusan.
 * @param {string} nama
 * @param {Function} fn
 */
function jalankanUji(nama, fn) {
  fn();
  console.log(`[PASS] ${nama}`);
}

jalankanUji("Kesetaraan FFT rekursif, FFT iteratif, dan DFT naive (< 1e-10)", () => {
  const n = 64;
  const x = Array.from(
    { length: n },
    (_, i) => Math.cos(0.35 * i) + 0.7 * Math.sin(1.1 * i) - 0.25
  );
  const ref = fft.dftNaive(x);
  const rec = fft.fftRadix2Recursive(x);
  const itr = fft.fftRadix2Iterative(x);

  let errRec = 0.0;
  let errItr = 0.0;
  for (let k = 0; k < n; k += 1) {
    errRec = Math.max(errRec, Math.hypot(rec[k].re - ref[k].re, rec[k].im - ref[k].im));
    errItr = Math.max(errItr, Math.hypot(itr[k].re - ref[k].re, itr[k].im - ref[k].im));
  }
  assert(errRec < 1e-10, `Galat FFT rekursif terlalu besar: ${errRec}`);
  assert(errItr < 1e-10, `Galat FFT iteratif terlalu besar: ${errItr}`);
});

jalankanUji("Rekonstruksi sempurna IFFT(FFT(x)) dan Teorema Parseval", () => {
  const n = 128;
  const x = Array.from(
    { length: n },
    (_, i) => 1.3 * Math.sin((2 * Math.PI * 7 * i) / n) + 0.5 * Math.cos((2 * Math.PI * 19 * i) / n)
  );
  const X = fft.fftRadix2Iterative(x);
  const xRek = fft.ifftRadix2(X);

  let errMaks = 0.0;
  for (let i = 0; i < n; i += 1) {
    errMaks = Math.max(errMaks, Math.abs(x[i] - xRek[i].re), Math.abs(xRek[i].im));
  }
  assert(errMaks < 1e-10, `Galat IFFT terlalu besar: ${errMaks}`);

  const parseval = fft.verifikasiParseval(x, X, 1e-10);
  assert.strictEqual(parseval.valid, true);
});

jalankanUji("Penghilangan noise spektral (Hard & Soft) meningkatkan SNR", () => {
  const n = 512;
  const asli = new Array(n);
  const berderau = new Array(n);
  // Generator pseudo-acak deterministik (LCG) untuk keterulangan uji
  let seed = 123456789;
  const randNormal = () => {
    seed = (1664525 * seed + 1013904223) >>> 0;
    const u1 = Math.max(seed / 4294967296.0, 1e-12);
    seed = (1664525 * seed + 1013904223) >>> 0;
    const u2 = seed / 4294967296.0;
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  };

  for (let i = 0; i < n; i += 1) {
    asli[i] =
      Math.sin((2 * Math.PI * 16 * i) / n) + 0.6 * Math.cos((2 * Math.PI * 44 * i) / n);
    berderau[i] = asli[i] + 0.4 * randNormal();
  }
  const snrAwal = fft.hitungSnrDb(asli, berderau);

  for (const mode of ["hard", "soft"]) {
    const res = fft.denoiseSpektralFft(berderau, 2.0, mode);
    const snrAkhir = fft.hitungSnrDb(asli, res.sinyalBersih);
    assert(
      snrAkhir - snrAwal > 4.0,
      `Delta SNR mode=${mode} terlalu kecil: ${(snrAkhir - snrAwal).toFixed(2)} dB`
    );
  }
});

jalankanUji("Validasi panjang bukan pangkat dua dan zero-padding otomatis", () => {
  assert.throws(() => fft.fftRadix2Recursive([1, 2, 3], false), /pangkat dua/);
  assert.throws(() => fft.fftRadix2Iterative([1, 2, 3, 4, 5], false), /pangkat dua/);
  const padded = fft.fftRadix2Iterative([1, 2, 3, 4, 5], true);
  assert.strictEqual(padded.length, 8);
});

console.log("[ALL PASS] Seluruh pengujian JS Fast Fourier Transform Math Library lulus.");
