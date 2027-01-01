/**
 * Unit Test untuk Library Matematis Transformasi Fourier Kontinu (Node.js).
 *
 * Menguji 4 pasangan CFT analitis eksak, sifat linearitas, pergeseran waktu,
 * penskalaan waktu, rekonstruksi ICFT, Teorema Konvolusi, dan Teorema Plancherel.
 */

"use strict";

const assert = require("assert");
const path = require("path");
const cft = require(path.join(__dirname, "LIBRARY - (Continuous Fourier Transform) Math Library.js"));

/** Menjalankan seluruh pengujian unit JavaScript untuk CFT Math Library. */
function runAllTests() {
  const { grid: xiVals } = cft.uniformGrid(-3.0, 3.0, 60);

  // 1. Pasangan Gaussian
  const { grid: tGauss } = cft.uniformGrid(-6.0, 6.0, 800);
  const gNum = cft.cftNumerical((t) => cft.gaussianPulse(t, 2.0), xiVals, tGauss, "simpson");
  const gEx = xiVals.map((xi) => cft.gaussianCftExact(xi, 2.0));
  const errG = cft.computeErrorMetrics(gNum, gEx);
  assert(errG.maxAbsError < 1e-8, `Gaussian CFT error terlalu besar: ${errG.maxAbsError}`);

  // 2. Pasangan Rect -> Sinc
  const { grid: tRect } = cft.uniformGrid(-5.0, 5.0, 2000);
  const rNum = cft.cftNumerical((t) => cft.rectPulse(t, 2.0), xiVals, tRect, "simpson");
  const rEx = xiVals.map((xi) => cft.rectCftExact(xi, 2.0));
  const errR = cft.computeErrorMetrics(rNum, rEx);
  assert(errR.maxAbsError < 1e-7, `Rect-Sinc CFT error terlalu besar: ${errR.maxAbsError}`);

  // 3. Pasangan Eksponensial 1-sisi & 2-sisi
  const { grid: tExp } = cft.uniformGrid(-10.0, 10.0, 2400);
  const e1Num = cft.cftNumerical((t) => cft.expDecayOneSided(t, 2.5), xiVals, tExp, "simpson");
  const e1Ex = xiVals.map((xi) => cft.expDecayOneSidedCftExact(xi, 2.5));
  const errE1 = cft.computeErrorMetrics(e1Num, e1Ex);
  assert(errE1.maxAbsError < 1e-6, `Exp 1-sided CFT error terlalu besar: ${errE1.maxAbsError}`);

  const e2Num = cft.cftNumerical((t) => cft.expDecayTwoSided(t, 2.0), xiVals, tExp, "simpson");
  const e2Ex = xiVals.map((xi) => cft.expDecayTwoSidedCftExact(xi, 2.0));
  const errE2 = cft.computeErrorMetrics(e2Num, e2Ex);
  assert(errE2.maxAbsError < 1e-6, `Exp 2-sided CFT error terlalu besar: ${errE2.maxAbsError}`);

  // 4. Sifat linearitas, pergeseran waktu, penskalaan waktu
  const f = (t) => cft.gaussianPulse(t, 1.5);
  const g = (t) => cft.gaussianPulse(t, 3.0);
  const fHat = cft.cftNumerical(f, xiVals, tGauss, "simpson");
  const gHat = cft.cftNumerical(g, xiVals, tGauss, "simpson");
  const linLhs = cft.cftNumerical((t) => 2.0 * f(t) - 1.5 * g(t), xiVals, tGauss, "simpson");
  const linRhs = fHat.map((fh, i) => fh.scale(2.0).sub(gHat[i].scale(1.5)));
  assert(cft.computeErrorMetrics(linLhs, linRhs).maxAbsError < 1e-10, "Linearitas CFT gagal");

  const t0 = 0.6;
  const shiftLhs = cft.cftNumerical((t) => f(t - t0), xiVals, tGauss, "simpson");
  const shiftRhs = fHat.map((fh, i) => fh.mul(cft.Complex.expI(-2.0 * Math.PI * xiVals[i] * t0)));
  assert(cft.computeErrorMetrics(shiftLhs, shiftRhs).maxAbsError < 1e-8, "Pergeseran waktu CFT gagal");

  const scale = 2.0;
  const scaleLhs = cft.cftNumerical((t) => f(scale * t), xiVals, tGauss, "simpson");
  const scaleRhs = xiVals.map((xi) => cft.gaussianCftExact(xi / scale, 1.5).scale(1.0 / scale));
  assert(cft.computeErrorMetrics(scaleLhs, scaleRhs).maxAbsError < 1e-8, "Penskalaan waktu CFT gagal");

  // 5. Rekonstruksi ICFT & Teorema Plancherel
  const { grid: tRecGrid } = cft.uniformGrid(-5.0, 5.0, 320);
  const { grid: xiRecGrid } = cft.uniformGrid(-4.0, 4.0, 320);
  const fSamples = tRecGrid.map((t) => cft.gaussianPulse(t, 2.0));
  const spec = cft.cftNumerical(fSamples, xiRecGrid, tRecGrid, "simpson");
  const rec = cft.icftNumerical(spec, tRecGrid, xiRecGrid, "simpson");
  const recMetrics = cft.computeErrorMetrics(rec, fSamples);
  assert(recMetrics.rmse < 1e-7, `Rekonstruksi ICFT gagal: RMSE=${recMetrics.rmse}`);

  const planch = cft.verifyPlancherel(tRecGrid, fSamples, xiRecGrid, spec, "simpson");
  assert(planch.relativeError < 1e-7, `Plancherel gagal: relErr=${planch.relativeError}`);

  // 6. Teorema Konvolusi
  const { grid: tEval } = cft.uniformGrid(-3.0, 3.0, 40);
  const { grid: tauGrid } = cft.uniformGrid(-6.0, 6.0, 360);
  const convTime = cft.convolveContinuous(
    (t) => cft.gaussianPulse(t, 1.0),
    (t) => cft.gaussianPulse(t, 2.0),
    tEval,
    tauGrid,
    "simpson"
  );
  const convExact = tEval.map((t) => Math.sqrt(Math.PI / 3.0) * Math.exp(-(2.0 / 3.0) * t * t));
  assert(cft.computeErrorMetrics(convTime, convExact).maxAbsError < 1e-6, "Konvolusi kontinu gagal");

  // 7. Validasi parameter
  assert.throws(() => cft.gaussianPulse(0, -1), /positif/);
  assert.throws(() => cft.integrateSimpsonComplex([1, 2, 3, 4], 0.1), /genap/);

  console.log(
    `[PASS] Seluruh pengujian JS CFT Math Library berhasil | GaussErr=${errG.maxAbsError.toExponential(2)} | ICFT_RMSE=${recMetrics.rmse.toExponential(2)} | PlancherelRelErr=${planch.relativeError.toExponential(2)}`
  );
}

runAllTests();
