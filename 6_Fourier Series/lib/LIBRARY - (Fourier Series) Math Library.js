/**
 * Library Matematis Mandiri: Deret Fourier (Fourier Series) — Node.js.
 *
 * Implementasi mandiri dari nol untuk integrasi numerik komposit (Trapesium & Simpson 1/3),
 * perhitungan koefisien Deret Fourier trigonometri, amplitudo-fase, eksponensial kompleks,
 * faktor sigma Lanczos, gelombang periodik kanonik, Teorema Parseval, dan metrik galat L^2.
 *
 * RUMUS MATEMATIS:
 * 1. omega_0 = 2 * pi / T
 * 2. f(t) ~= a_0 / 2 + sum_{k=1}^{N} [a_k * cos(k * omega_0 * t) + b_k * sin(k * omega_0 * t)]
 * 3. a_0 = (2 / T) * integral_0^T f(t) dt
 *    a_k = (2 / T) * integral_0^T f(t) * cos(k * omega_0 * t) dt
 *    b_k = (2 / T) * integral_0^T f(t) * sin(k * omega_0 * t) dt
 * 4. c_k = sqrt(a_k^2 + b_k^2), phi_k = atan2(-b_k, a_k)
 * 5. C_k = (1 / T) * integral_0^T f(t) * exp(-i * k * omega_0 * t) dt
 * 6. sigma_k = sin(pi * k / (N + 1)) / (pi * k / (N + 1))
 * 7. Parseval: (1 / T) * integral_0^T |f(t)|^2 dt = (a_0 / 2)^2 + (1 / 2) * sum (a_k^2 + b_k^2)
 */

"use strict";

/**
 * Memastikan parameter bernilai bilangan positif berhingga.
 * @param {number} value Nilai yang diperiksa.
 * @param {string} name Nama parameter.
 * @returns {number} Nilai valid.
 */
function validatePositive(value, name) {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    throw new Error(`Parameter '${name}' harus bernilai positif berhingga, diperoleh ${value}.`);
  }
  return value;
}

/**
 * Memastikan parameter berupa bilangan bulat non-negatif.
 * @param {number} value Nilai yang diperiksa.
 * @param {string} name Nama parameter.
 * @returns {number} Nilai bulat valid.
 */
function validateNonNegativeInt(value, name) {
  if (!Number.isInteger(value) || value < 0) {
    throw new Error(`Parameter '${name}' harus bilangan bulat >= 0, diperoleh ${value}.`);
  }
  return value;
}

/**
 * Memastikan jumlah subinterval integrasi valid.
 * @param {number} nSubintervals Jumlah subinterval.
 * @param {boolean} requireEven Wajib genap untuk Simpson 1/3.
 * @returns {number} Jumlah subinterval valid.
 */
function validateSubintervals(nSubintervals, requireEven = false) {
  if (!Number.isInteger(nSubintervals) || nSubintervals < 2) {
    throw new Error(`nSubintervals harus bilangan bulat >= 2, diperoleh ${nSubintervals}.`);
  }
  if (requireEven && nSubintervals % 2 !== 0) {
    throw new Error(`Aturan Simpson 1/3 memerlukan nSubintervals genap, diperoleh ${nSubintervals}.`);
  }
  return nSubintervals;
}

/**
 * Menghitung integral tentu real dengan Aturan Trapesium Komposit.
 *
 * RUMUS MATEMATIS:
 *   integral_a^b g(t) dt ~= h * [0.5 * (g(t_0) + g(t_M)) + sum_{j=1}^{M-1} g(t_j)]
 *
 * @param {function(number): number} func Fungsi integran real.
 * @param {number} a Batas bawah.
 * @param {number} b Batas atas.
 * @param {number} [nSubintervals=2000] Jumlah subinterval.
 * @param {number} [endpointEps=0] Fraksi pergeseran ujung untuk limit sepihak.
 * @returns {number} Nilai aproksimasi integral.
 */
function integrateTrapezoid(func, a, b, nSubintervals = 2000, endpointEps = 0.0) {
  const m = validateSubintervals(nSubintervals, false);
  if (a === b) return 0.0;
  const h = (b - a) / m;
  const eps = endpointEps * Math.abs(h);
  const tStart = b > a ? a + eps : a - eps;
  const tEnd = b > a ? b - eps : b + eps;

  let total = 0.5 * (func(tStart) + func(tEnd));
  for (let j = 1; j < m; j++) {
    total += func(a + j * h);
  }
  return total * h;
}

/**
 * Menghitung integral tentu real dengan Aturan Simpson 1/3 Komposit.
 *
 * RUMUS MATEMATIS:
 *   integral_a^b g(t) dt ~= (h / 3) * [g(t_0) + g(t_M) + 4*sum_{ganjil} g(t_j) + 2*sum_{genap} g(t_j)]
 *
 * @param {function(number): number} func Fungsi integran real.
 * @param {number} a Batas bawah.
 * @param {number} b Batas atas.
 * @param {number} [nSubintervals=2000] Jumlah subinterval genap.
 * @param {number} [endpointEps=0] Fraksi pergeseran ujung.
 * @returns {number} Nilai aproksimasi integral.
 */
function integrateSimpson(func, a, b, nSubintervals = 2000, endpointEps = 0.0) {
  const m = validateSubintervals(nSubintervals, true);
  if (a === b) return 0.0;
  const h = (b - a) / m;
  const eps = endpointEps * Math.abs(h);
  const tStart = b > a ? a + eps : a - eps;
  const tEnd = b > a ? b - eps : b + eps;

  const endSum = func(tStart) + func(tEnd);
  let oddSum = 0.0;
  let evenSum = 0.0;
  for (let j = 1; j < m; j++) {
    const val = func(a + j * h);
    if (j % 2 === 1) {
      oddSum += val;
    } else {
      evenSum += val;
    }
  }
  return (h / 3.0) * (endSum + 4.0 * oddSum + 2.0 * evenSum);
}

/**
 * Menghitung modulo positif dalam rentang [0, T).
 * @param {number} x Nilai masukan.
 * @param {number} period Periode T > 0.
 * @returns {number} Nilai x mod T pada [0, T).
 */
function positiveMod(x, period) {
  return ((x % period) + period) % period;
}

/**
 * Mengevaluasi gelombang gigi gergaji periodik p(t) = A_0 + (2A/T)*(T/2 - (t mod T)).
 * @param {number} t Waktu.
 * @param {number} [amplitude=1.0] Amplitudo A.
 * @param {number} [period=1.0] Periode T.
 * @param {number} [offset=0.0] Pergeseran DC A_0.
 * @returns {number} Nilai gelombang p(t).
 */
function sawtoothWave(t, amplitude = 1.0, period = 1.0, offset = 0.0) {
  const T = validatePositive(period, "period");
  const u = positiveMod(t, T);
  return offset + ((2.0 * amplitude) / T) * (0.5 * T - u);
}

/**
 * Koefisien eksak gelombang gigi gergaji: a_0 = 2A_0, a_k = 0, b_k = 2A / (k * pi).
 * @param {number} nHarmonics Orde harmonik N.
 * @param {number} [amplitude=1.0] Amplitudo A.
 * @param {number} [offset=0.0] Pergeseran DC A_0.
 * @returns {{a0: number, ak: number[], bk: number[]}} Koefisien eksak.
 */
function sawtoothExactCoefficients(nHarmonics, amplitude = 1.0, offset = 0.0) {
  const n = validateNonNegativeInt(nHarmonics, "nHarmonics");
  const ak = [];
  const bk = [];
  for (let k = 1; k <= n; k++) {
    ak.push(0.0);
    bk.push((2.0 * amplitude) / (k * Math.PI));
  }
  return { a0: 2.0 * offset, ak, bk };
}

/**
 * Mengevaluasi gelombang kotak ganjil periodik berperiode T.
 * @param {number} t Waktu.
 * @param {number} [amplitude=1.0] Amplitudo A.
 * @param {number} [period=1.0] Periode T.
 * @param {number} [offset=0.0] Pergeseran DC A_0.
 * @returns {number} Nilai gelombang kotak.
 */
function squareWave(t, amplitude = 1.0, period = 1.0, offset = 0.0) {
  const T = validatePositive(period, "period");
  const u = positiveMod(t, T);
  const halfT = 0.5 * T;
  const tol = 1e-12 * T;
  if (u < tol || Math.abs(u - halfT) < tol || Math.abs(u - T) < tol) {
    return offset;
  }
  return offset + (u < halfT ? amplitude : -amplitude);
}

/**
 * Koefisien eksak gelombang kotak ganjil: b_k = 4A / (k * pi) untuk k ganjil.
 * @param {number} nHarmonics Orde harmonik N.
 * @param {number} [amplitude=1.0] Amplitudo A.
 * @param {number} [offset=0.0] Pergeseran DC A_0.
 * @returns {{a0: number, ak: number[], bk: number[]}} Koefisien eksak.
 */
function squareExactCoefficients(nHarmonics, amplitude = 1.0, offset = 0.0) {
  const n = validateNonNegativeInt(nHarmonics, "nHarmonics");
  const ak = [];
  const bk = [];
  for (let k = 1; k <= n; k++) {
    ak.push(0.0);
    bk.push(k % 2 === 1 ? (4.0 * amplitude) / (k * Math.PI) : 0.0);
  }
  return { a0: 2.0 * offset, ak, bk };
}

/**
 * Mengevaluasi gelombang segitiga genap kontinu berperiode T.
 * @param {number} t Waktu.
 * @param {number} [amplitude=1.0] Amplitudo A.
 * @param {number} [period=1.0] Periode T.
 * @param {number} [offset=0.0] Pergeseran DC A_0.
 * @returns {number} Nilai gelombang segitiga.
 */
function triangleWave(t, amplitude = 1.0, period = 1.0, offset = 0.0) {
  const T = validatePositive(period, "period");
  const u = positiveMod(t, T) / T;
  return offset + amplitude * (4.0 * Math.abs(u - 0.5) - 1.0);
}

/**
 * Koefisien eksak gelombang segitiga genap: a_k = 8A / (pi^2 * k^2) untuk k ganjil.
 * @param {number} nHarmonics Orde harmonik N.
 * @param {number} [amplitude=1.0] Amplitudo A.
 * @param {number} [offset=0.0] Pergeseran DC A_0.
 * @returns {{a0: number, ak: number[], bk: number[]}} Koefisien eksak.
 */
function triangleExactCoefficients(nHarmonics, amplitude = 1.0, offset = 0.0) {
  const n = validateNonNegativeInt(nHarmonics, "nHarmonics");
  const ak = [];
  const bk = [];
  for (let k = 1; k <= n; k++) {
    ak.push(k % 2 === 1 ? (8.0 * amplitude) / (Math.PI * Math.PI * k * k) : 0.0);
    bk.push(0.0);
  }
  return { a0: 2.0 * offset, ak, bk };
}

/**
 * Menghitung koefisien Deret Fourier trigonometri (a_0, a_k, b_k) secara numerik.
 *
 * RUMUS MATEMATIS:
 *   a_0 = (2 / T) * integral_0^T f(t) dt
 *   a_k = (2 / T) * integral_0^T f(t) * cos(k * omega_0 * t) dt
 *   b_k = (2 / T) * integral_0^T f(t) * sin(k * omega_0 * t) dt
 *
 * @param {function(number): number} func Fungsi periodik f(t).
 * @param {number} period Periode T.
 * @param {number} nHarmonics Jumlah harmonik N.
 * @param {number} [nSubintervals=2000] Jumlah subinterval integrasi.
 * @param {string} [method="simpson"] Metode integrasi ("simpson" atau "trapezoid").
 * @returns {{period: number, omega0: number, a0: number, ak: number[], bk: number[]}} Koefisien Fourier.
 */
function computeFourierCoefficients(func, period, nHarmonics, nSubintervals = 2000, method = "simpson") {
  const T = validatePositive(period, "period");
  const n = validateNonNegativeInt(nHarmonics, "nHarmonics");
  const mode = String(method).trim().toLowerCase();
  if (mode !== "simpson" && mode !== "trapezoid") {
    throw new Error(`Metode integrasi tidak dikenal: '${method}'.`);
  }
  const integrator = mode === "simpson" ? integrateSimpson : integrateTrapezoid;
  const omega0 = (2.0 * Math.PI) / T;
  const eps = 1e-9;

  const a0 = (2.0 / T) * integrator(func, 0.0, T, nSubintervals, eps);
  const ak = [];
  const bk = [];
  for (let k = 1; k <= n; k++) {
    const wk = k * omega0;
    ak.push((2.0 / T) * integrator((t) => func(t) * Math.cos(wk * t), 0.0, T, nSubintervals, eps));
    bk.push((2.0 / T) * integrator((t) => func(t) * Math.sin(wk * t), 0.0, T, nSubintervals, eps));
  }
  return { period: T, omega0, a0, ak, bk };
}

/**
 * Mengonversi (a_k, b_k) ke bentuk amplitudo-fase (c_k, phi_k).
 * @param {number[]} ak Vektor a_k.
 * @param {number[]} bk Vektor b_k.
 * @returns {{amplitudes: number[], phases: number[]}} Amplitudo dan fase.
 */
function computeAmplitudePhase(ak, bk) {
  if (ak.length !== bk.length) {
    throw new Error("Panjang vektor ak dan bk harus sama.");
  }
  const amplitudes = [];
  const phases = [];
  for (let i = 0; i < ak.length; i++) {
    const ck = Math.hypot(ak[i], bk[i]);
    const phi = ck > 1e-15 ? Math.atan2(-bk[i], ak[i]) : 0.0;
    amplitudes.push(ck);
    phases.push(phi);
  }
  return { amplitudes, phases };
}

/**
 * Menghitung koefisien Deret Fourier eksponensial kompleks C_k untuk k = -N..N.
 *
 * RUMUS MATEMATIS:
 *   C_k = (1 / T) * integral_0^T f(t) * [cos(k*omega_0*t) - i*sin(k*omega_0*t)] dt
 *
 * @param {function(number): number} func Fungsi periodik f(t).
 * @param {number} period Periode T.
 * @param {number} nHarmonics Orde N.
 * @param {number} [nSubintervals=2000] Jumlah subinterval genap.
 * @returns {Map<number, {re: number, im: number}>} Peta k -> C_k.
 */
function computeComplexCoefficients(func, period, nHarmonics, nSubintervals = 2000) {
  const T = validatePositive(period, "period");
  const n = validateNonNegativeInt(nHarmonics, "nHarmonics");
  const omega0 = (2.0 * Math.PI) / T;
  const eps = 1e-9;
  const coeffs = new Map();

  for (let k = -n; k <= n; k++) {
    const wk = k * omega0;
    const re = (1.0 / T) * integrateSimpson((t) => func(t) * Math.cos(wk * t), 0.0, T, nSubintervals, eps);
    const im = (1.0 / T) * integrateSimpson((t) => -func(t) * Math.sin(wk * t), 0.0, T, nSubintervals, eps);
    coeffs.set(k, { re, im });
  }
  return coeffs;
}

/**
 * Menghitung faktor sigma Lanczos untuk peredaman fenomena Gibbs.
 * @param {number} k Indeks harmonik.
 * @param {number} nHarmonics Jumlah harmonik N.
 * @returns {number} Nilai faktor sigma_k.
 */
function lanczosSigmaFactor(k, nHarmonics) {
  validateNonNegativeInt(k, "k");
  const n = validateNonNegativeInt(nHarmonics, "nHarmonics");
  if (k === 0) return 1.0;
  const arg = (Math.PI * k) / (n + 1);
  return Math.sin(arg) / arg;
}

/**
 * Mengevaluasi Deret Fourier trigonometri S_N(t) untuk satu nilai t atau larik t.
 * @param {number|number[]} tValues Titik waktu evaluasi.
 * @param {number} a0 Koefisien a_0.
 * @param {number[]} ak Koefisien a_k.
 * @param {number[]} bk Koefisien b_k.
 * @param {number} period Periode T.
 * @param {boolean} [useLanczos=false] Aktifkan peredam Lanczos.
 * @returns {number|number[]} Nilai evaluasi S_N(t).
 */
function evaluateFourierSeries(tValues, a0, ak, bk, period, useLanczos = false) {
  const T = validatePositive(period, "period");
  if (ak.length !== bk.length) {
    throw new Error("Panjang vektor ak dan bk harus sama.");
  }
  const n = ak.length;
  const omega0 = (2.0 * Math.PI) / T;
  const weights = [];
  for (let k = 1; k <= n; k++) {
    weights.push(useLanczos ? lanczosSigmaFactor(k, n) : 1.0);
  }

  const evalSingle = (t) => {
    let total = 0.5 * a0;
    for (let i = 0; i < n; i++) {
      const theta = (i + 1) * omega0 * t;
      total += weights[i] * (ak[i] * Math.cos(theta) + bk[i] * Math.sin(theta));
    }
    return total;
  };

  if (Array.isArray(tValues)) {
    return tValues.map(evalSingle);
  }
  return evalSingle(tValues);
}

/**
 * Mengevaluasi Deret Fourier bentuk eksponensial kompleks pada titik t.
 * @param {number} t Titik waktu.
 * @param {Map<number, {re: number, im: number}>} complexCoeffs Peta koefisien C_k.
 * @param {number} period Periode T.
 * @returns {{re: number, im: number}} Nilai kompleks S_N(t).
 */
function evaluateComplexFourierSeries(t, complexCoeffs, period) {
  const T = validatePositive(period, "period");
  const omega0 = (2.0 * Math.PI) / T;
  let re = 0.0;
  let im = 0.0;
  for (const [k, ck] of complexCoeffs.entries()) {
    const theta = k * omega0 * t;
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    re += ck.re * c - ck.im * s;
    im += ck.re * s + ck.im * c;
  }
  return { re, im };
}

/**
 * Memverifikasi Teorema Parseval untuk konservasi daya rata-rata.
 * @param {function(number): number} func Fungsi periodik f(t).
 * @param {number} period Periode T.
 * @param {number} a0 Koefisien a_0.
 * @param {number[]} ak Koefisien a_k.
 * @param {number[]} bk Koefisien b_k.
 * @param {number} [nSubintervals=2000] Jumlah subinterval genap.
 * @returns {{timePower: number, freqPower: number, absDiff: number, energyRatio: number}} Hasil verifikasi.
 */
function verifyParseval(func, period, a0, ak, bk, nSubintervals = 2000) {
  const T = validatePositive(period, "period");
  const timePower = (1.0 / T) * integrateSimpson((t) => func(t) * func(t), 0.0, T, nSubintervals, 1e-9);
  let sumSq = 0.0;
  for (let i = 0; i < ak.length; i++) {
    sumSq += ak[i] * ak[i] + bk[i] * bk[i];
  }
  const freqPower = (0.5 * a0) ** 2 + 0.5 * sumSq;
  return {
    timePower,
    freqPower,
    absDiff: Math.abs(timePower - freqPower),
    energyRatio: timePower > 0.0 ? freqPower / timePower : 1.0,
  };
}

/**
 * Menghitung metrik galat ISE, MSE, RMSE, dan SNR (dB) pada satu periode [0, T].
 * @param {function(number): number} func Fungsi asli f(t).
 * @param {number} period Periode T.
 * @param {number} a0 Koefisien a_0.
 * @param {number[]} ak Koefisien a_k.
 * @param {number[]} bk Koefisien b_k.
 * @param {number} [nSubintervals=2000] Jumlah subinterval genap.
 * @param {boolean} [useLanczos=false] Aktifkan peredam Lanczos.
 * @returns {{ise: number, mse: number, rmse: number, snrDb: number}} Metrik galat.
 */
function computeErrorMetrics(func, period, a0, ak, bk, nSubintervals = 2000, useLanczos = false) {
  const T = validatePositive(period, "period");
  const ise = integrateSimpson(
    (t) => {
      const diff = func(t) - evaluateFourierSeries(t, a0, ak, bk, T, useLanczos);
      return diff * diff;
    },
    0.0,
    T,
    nSubintervals,
    1e-9
  );
  const signalEnergy = integrateSimpson((t) => func(t) * func(t), 0.0, T, nSubintervals, 1e-9);
  const mse = ise / T;
  const rmse = Math.sqrt(Math.max(mse, 0.0));
  const snrDb = ise > 1e-18 && signalEnergy > 0.0 ? 10.0 * Math.log10(signalEnergy / ise) : Infinity;
  return { ise, mse, rmse, snrDb };
}

module.exports = {
  integrateTrapezoid,
  integrateSimpson,
  sawtoothWave,
  sawtoothExactCoefficients,
  squareWave,
  squareExactCoefficients,
  triangleWave,
  triangleExactCoefficients,
  computeFourierCoefficients,
  computeAmplitudePhase,
  computeComplexCoefficients,
  lanczosSigmaFactor,
  evaluateFourierSeries,
  evaluateComplexFourierSeries,
  verifyParseval,
  computeErrorMetrics,
};
