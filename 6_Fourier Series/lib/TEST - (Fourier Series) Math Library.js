/**
 * Unit Test untuk Library Matematis Deret Fourier (Node.js).
 *
 * Menguji ortogonalitas basis, akurasi koefisien gigi gergaji/kotak/segitiga,
 * konvergensi Parseval, kesetaraan bentuk trigonometri vs kompleks, redaman
 * Lanczos untuk fenomena Gibbs, serta validasi parameter.
 */

"use strict";

const assert = require("assert");
const path = require("path");
const fsLib = require(path.join(__dirname, "LIBRARY - (Fourier Series) Math Library.js"));

/**
 * Memeriksa kedekatan dua bilangan real dalam toleransi tertentu.
 * @param {number} actual Nilai aktual.
 * @param {number} expected Nilai referensi.
 * @param {number} tol Toleransi absolut maksimum.
 * @param {string} label Deskripsi pengujian.
 */
function assertClose(actual, expected, tol, label) {
  const err = Math.abs(actual - expected);
  assert(
    err <= tol,
    `[GAGAL] ${label}: actual=${actual}, expected=${expected}, err=${err} > tol=${tol}`
  );
}

/**
 * Menjalankan seluruh rangkaian pengujian unit Deret Fourier (JavaScript).
 */
function runAllTests() {
  // 1. Uji ortogonalitas sinus-kosinus pada [0, T]
  const T0 = 2.0;
  const w0 = (2.0 * Math.PI) / T0;
  const orthCosSin = (2.0 / T0) * fsLib.integrateSimpson((t) => Math.cos(2 * w0 * t) * Math.sin(3 * w0 * t), 0, T0, 1000);
  const normSin = (2.0 / T0) * fsLib.integrateSimpson((t) => Math.sin(2 * w0 * t) ** 2, 0, T0, 1000);
  assertClose(orthCosSin, 0.0, 1e-10, "Ortogonalitas cos(2w0t) dan sin(3w0t)");
  assertClose(normSin, 1.0, 1e-10, "Normalisasi sin(2w0t)");

  // 2. Uji koefisien gelombang gigi gergaji vs analitis 2A/(k*pi)
  const Tsaw = 0.0002;
  const Asaw = 1.8;
  const numSaw = fsLib.computeFourierCoefficients((t) => fsLib.sawtoothWave(t, Asaw, Tsaw), Tsaw, 6, 2000, "simpson");
  const exSaw = fsLib.sawtoothExactCoefficients(6, Asaw);
  assertClose(numSaw.a0, 0.0, 1e-8, "Sawtooth a0");
  for (let i = 0; i < 6; i++) {
    assertClose(numSaw.ak[i], exSaw.ak[i], 1e-8, `Sawtooth a_${i + 1}`);
    assertClose(numSaw.bk[i], exSaw.bk[i], 1e-8, `Sawtooth b_${i + 1}`);
  }

  // 3. Uji koefisien gelombang kotak vs analitis 4A/(k*pi) untuk k ganjil
  const numSq = fsLib.computeFourierCoefficients((t) => fsLib.squareWave(t, 1.0, 1.0), 1.0, 7, 2000, "simpson");
  const exSq = fsLib.squareExactCoefficients(7, 1.0);
  for (let i = 0; i < 7; i++) {
    assertClose(numSq.ak[i], exSq.ak[i], 1e-8, `Square a_${i + 1}`);
    assertClose(numSq.bk[i], exSq.bk[i], 1e-7, `Square b_${i + 1}`);
  }

  // 4. Uji koefisien gelombang segitiga vs analitis 8A/(pi^2*k^2)
  const numTri = fsLib.computeFourierCoefficients((t) => fsLib.triangleWave(t, 2.0, 3.0), 3.0, 5, 2000, "simpson");
  const exTri = fsLib.triangleExactCoefficients(5, 2.0);
  for (let i = 0; i < 5; i++) {
    assertClose(numTri.ak[i], exTri.ak[i], 1e-8, `Triangle a_${i + 1}`);
    assertClose(numTri.bk[i], exTri.bk[i], 1e-8, `Triangle b_${i + 1}`);
  }

  // 5. Uji Parseval dan kesetaraan bentuk trigonometri vs eksponensial kompleks
  const Tpoly = 2.0 * Math.PI;
  const poly = (t) => 1.0 + 2.0 * Math.cos(t) - 1.5 * Math.sin(2.0 * t);
  const cTrig = fsLib.computeFourierCoefficients(poly, Tpoly, 4, 1000);
  const cComp = fsLib.computeComplexCoefficients(poly, Tpoly, 4, 1000);
  const pv = fsLib.verifyParseval(poly, Tpoly, cTrig.a0, cTrig.ak, cTrig.bk, 1000);
  assertClose(pv.absDiff, 0.0, 1e-9, "Identitas Parseval polinomial trigonometri");

  const { amplitudes, phases } = fsLib.computeAmplitudePhase(cTrig.ak, cTrig.bk);
  for (const t of [0.1, 1.2, 3.7, 5.4]) {
    const valTrig = fsLib.evaluateFourierSeries(t, cTrig.a0, cTrig.ak, cTrig.bk, Tpoly);
    const valComp = fsLib.evaluateComplexFourierSeries(t, cComp, Tpoly);
    let valAmp = 0.5 * cTrig.a0;
    for (let i = 0; i < amplitudes.length; i++) {
      valAmp += amplitudes[i] * Math.cos((i + 1) * t + phases[i]);
    }
    assertClose(valTrig, poly(t), 1e-9, `Rekonstruksi trigonometri t=${t}`);
    assertClose(valComp.re, valTrig, 1e-9, `Rekonstruksi kompleks (real) t=${t}`);
    assertClose(valComp.im, 0.0, 1e-9, `Rekonstruksi kompleks (imag) t=${t}`);
    assertClose(valAmp, valTrig, 1e-9, `Rekonstruksi amplitudo-fase t=${t}`);
  }

  // 6. Uji redaman fenomena Gibbs oleh faktor sigma Lanczos
  const sq51 = fsLib.squareExactCoefficients(51, 1.0);
  const ts = [];
  for (let i = 0; i < 400; i++) ts.push(0.001 + i * 0.0005);
  const peakRaw = Math.max(...fsLib.evaluateFourierSeries(ts, sq51.a0, sq51.ak, sq51.bk, 1.0, false));
  const peakLanczos = Math.max(...fsLib.evaluateFourierSeries(ts, sq51.a0, sq51.ak, sq51.bk, 1.0, true));
  assert(peakRaw > 1.15, "Overshoot Gibbs pada N=51 harus > 1.15");
  assert(peakLanczos < 1.03, "Faktor sigma Lanczos harus meredam puncak < 1.03");

  // 7. Uji validasi input
  assert.throws(() => fsLib.computeFourierCoefficients(Math.sin, -1, 3), /positif/);
  assert.throws(() => fsLib.integrateSimpson(Math.sin, 0, 1, 99), /genap/);

  console.log(
    `[PASS] Seluruh pengujian JS Fourier Series Math Library berhasil | PeakGibbs=${peakRaw.toFixed(4)}, PeakLanczos=${peakLanczos.toFixed(4)}`
  );
}

runAllTests();
