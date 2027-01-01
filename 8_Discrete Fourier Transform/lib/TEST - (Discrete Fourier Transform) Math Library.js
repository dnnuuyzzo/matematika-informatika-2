/**
 * Unit Test untuk Library Matematis Mandiri Discrete Fourier Transform (DFT) - Node.js.
 *
 * Memverifikasi ketepatan sinyal sinusoidal murni, sudut fase eksak pi/4,
 * rekonstruksi DFT -> IDFT, Teorema Parseval, simetri konjugat sinyal riil,
 * serta penanganan masukan tidak valid.
 *
 * RUMUS MATEMATIS YANG DIVERIFIKASI:
 * - X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2*pi*k*n / N)
 * - x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(+i * 2*pi*k*n / N)
 * - sum |x[n]|^2 == (1/N) * sum |X[k]|^2
 * - X[N - k] == conj(X[k])
 */

"use strict";

const assert = require("assert");
const path = require("path");
const dft = require(path.join(
  __dirname,
  "LIBRARY - (Discrete Fourier Transform) Math Library.js"
));

/**
 * Menjalankan satu kasus uji dengan pelaporan hasil yang rapi.
 * @param {string} nama
 * @param {Function} fn
 */
function jalankanUji(nama, fn) {
  fn();
  console.log(`[PASS] ${nama}`);
}

jalankanUji("Sinyal sinusoidal murni menghasilkan puncak eksak di bin k=6", () => {
  const n = 64;
  const fs = 640.0;
  const kTarget = 6;
  const ampTarget = 2.25;
  const fTarget = (kTarget * fs) / n;

  const x = Array.from({ length: n }, (_, idx) =>
    ampTarget * Math.cos((2.0 * Math.PI * kTarget * idx) / n)
  );
  const X = dft.dftManual(x);
  const freqs = dft.binFrekuensi(n, fs, true);
  const amps = dft.spektrumAmplitudo(X);
  const dom = dft.frekuensiDominan(freqs, amps, 1.0);

  assert.strictEqual(dom.bin, kTarget);
  assert(Math.abs(dom.frekuensiHz - fTarget) < 1e-11);
  assert(Math.abs(dom.amplitudo - ampTarget) < 1e-11);
});

jalankanUji("Sudut fase eksak phi[k] = pi/4 terverifikasi", () => {
  const n = 64;
  const kTarget = 5;
  const faseTarget = Math.PI / 4.0;
  const ampTarget = 1.5;

  const x = Array.from({ length: n }, (_, idx) =>
    ampTarget * Math.cos((2.0 * Math.PI * kTarget * idx) / n + faseTarget)
  );
  const X = dft.dftManual(x);
  const amps = dft.spektrumAmplitudo(X);
  const fase = dft.spektrumFase(X, true, 1e-6);

  assert(Math.abs(amps[kTarget] - ampTarget) < 1e-11);
  assert(Math.abs(fase[kTarget] - faseTarget) < 1e-11);
});

jalankanUji("Rekonstruksi DFT -> IDFT memiliki galat < 1e-11", () => {
  const n = 48;
  const xAsli = Array.from(
    { length: n },
    (_, idx) => Math.sin(0.3 * idx) + 0.6 * Math.cos(0.8 * idx) - 0.2
  );
  const X = dft.dftManual(xAsli);
  const xRek = dft.idftManual(X);

  let galatMaks = 0.0;
  let imajMaks = 0.0;
  for (let i = 0; i < n; i += 1) {
    galatMaks = Math.max(galatMaks, Math.abs(xAsli[i] - xRek[i].re));
    imajMaks = Math.max(imajMaks, Math.abs(xRek[i].im));
  }
  assert(galatMaks < 1e-11, `Galat rekonstruksi terlalu besar: ${galatMaks}`);
  assert(imajMaks < 1e-11, `Komponen imajiner sisa terlalu besar: ${imajMaks}`);
});

jalankanUji("Teorema Parseval dan simetri konjugat sinyal riil terpenuhi", () => {
  const n = 64;
  const x = Array.from(
    { length: n },
    (_, idx) => 1.1 * Math.cos(0.4 * idx) - 0.5 * Math.sin(1.2 * idx) + 0.25
  );
  const X = dft.dftManual(x);

  const parseval = dft.verifikasiParseval(x, X, 1e-11);
  assert.strictEqual(parseval.valid, true);
  assert(parseval.selisihAbsolut < 1e-11);

  const simetri = dft.verifikasiSimetriKonjugat(X, 1e-11);
  assert.strictEqual(simetri.valid, true);
  assert(simetri.galatMaksimum < 1e-11);
});

jalankanUji("Penanganan galat untuk masukan kosong dan parameter ilegal", () => {
  assert.throws(() => dft.dftManual([]), /tidak boleh kosong/);
  assert.throws(() => dft.idftManual([]), /tidak boleh kosong/);
  assert.throws(() => dft.binFrekuensi(0, 8000), /lebih besar dari 0/);
});

console.log("[ALL PASS] Seluruh pengujian JS Discrete Fourier Transform Math Library lulus.");
