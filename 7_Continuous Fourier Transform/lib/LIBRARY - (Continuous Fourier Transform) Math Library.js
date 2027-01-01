/**
 * Library Matematis Mandiri: Transformasi Fourier Kontinu (CFT) — Node.js.
 *
 * Implementasi mandiri dari nol untuk Forward CFT, Inverse CFT (berbasis aturan
 * Trapesium dan Simpson 1/3 komposit), empat pasangan CFT analitis eksak,
 * konvolusi kontinu, verifikasi Teorema Plancherel/Parseval, spektrum magnitudo
 * dan fase, serta perhitungan ketidakpastian waktu-frekuensi.
 *
 * RUMUS MATEMATIS:
 * 1. Forward CFT:  F(xi) = integral_{-inf}^{+inf} f(t) * exp(-i * 2 * pi * xi * t) dt
 * 2. Inverse CFT:  f(t)  = integral_{-inf}^{+inf} F(xi) * exp(+i * 2 * pi * xi * t) dxi
 * 3. Pasangan Eksak:
 *    - Gaussian:           exp(-alpha * t^2)   <-> sqrt(pi/alpha) * exp(-pi^2 * xi^2 / alpha)
 *    - Rect-Sinc:          rect(t / T)         <-> T * sinc(T * xi)
 *    - Eksponensial 1-sisi: exp(-a * t) * u(t) <-> 1 / (a + i * 2 * pi * xi)
 *    - Eksponensial 2-sisi: exp(-a * |t|)      <-> 2a / (a^2 + (2 * pi * xi)^2)
 * 4. Konvolusi kontinu:    (f * g)(t) = integral f(tau) * g(t - tau) dtau
 * 5. Teorema Plancherel:   integral |f(t)|^2 dt = integral |F(xi)|^2 dxi
 */

"use strict";

/**
 * Representasi bilangan kompleks sederhana (re + i * im).
 */
class Complex {
  /**
   * @param {number} re Bagian real.
   * @param {number} [im=0] Bagian imajiner.
   */
  constructor(re, im = 0.0) {
    this.re = re;
    this.im = im;
  }

  /** Penjumlahan bilangan kompleks. */
  add(other) {
    return new Complex(this.re + other.re, this.im + other.im);
  }

  /** Pengurangan bilangan kompleks. */
  sub(other) {
    return new Complex(this.re - other.re, this.im - other.im);
  }

  /** Perkalian bilangan kompleks. */
  mul(other) {
    return new Complex(
      this.re * other.re - this.im * other.im,
      this.re * other.im + this.im * other.re
    );
  }

  /** Perkalian dengan skalar real. */
  scale(s) {
    return new Complex(this.re * s, this.im * s);
  }

  /** Modulus |z| = sqrt(re^2 + im^2). */
  abs() {
    return Math.hypot(this.re, this.im);
  }

  /** Argumen / fase atan2(im, re) dalam radian. */
  phase() {
    return Math.atan2(this.im, this.re);
  }

  /** Mengonversi nilai angka atau Complex menjadi objek Complex. */
  static from(val) {
    if (val instanceof Complex) return val;
    if (typeof val === "number") return new Complex(val, 0.0);
    return new Complex(val.re || 0.0, val.im || 0.0);
  }

  /** Eksponensial imajiner murni: exp(i * theta) = cos(theta) + i * sin(theta). */
  static expI(theta) {
    return new Complex(Math.cos(theta), Math.sin(theta));
  }
}

/** Memastikan parameter real positif. */
function validatePositive(value, name) {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    throw new Error(`Parameter '${name}' harus bernilai positif berhingga, diperoleh ${value}.`);
  }
  return value;
}

/**
 * Membangun grid seragam sebanyak (nSubintervals + 1) titik pada [xMin, xMax].
 * @param {number} xMin Batas bawah.
 * @param {number} xMax Batas atas.
 * @param {number} nSubintervals Jumlah subinterval >= 2.
 * @returns {{grid: number[], dx: number}} Grid dan langkah dx.
 */
function uniformGrid(xMin, xMax, nSubintervals) {
  if (xMax <= xMin || !Number.isInteger(nSubintervals) || nSubintervals < 2) {
    throw new Error("Parameter grid tidak valid.");
  }
  const dx = (xMax - xMin) / nSubintervals;
  const grid = [];
  for (let j = 0; j <= nSubintervals; j++) {
    grid.push(xMin + j * dx);
  }
  return { grid, dx };
}

/**
 * Integrasi kompleks Aturan Trapesium Komposit.
 * @param {Array<number|Complex>} values Sampel pada grid seragam.
 * @param {number} dx Jarak langkah.
 * @returns {Complex} Nilai integral.
 */
function integrateTrapezoidComplex(values, dx) {
  validatePositive(dx, "dx");
  if (values.length < 2) throw new Error("Minimal 2 sampel diperlukan.");
  let re = 0.5 * (Complex.from(values[0]).re + Complex.from(values[values.length - 1]).re);
  let im = 0.5 * (Complex.from(values[0]).im + Complex.from(values[values.length - 1]).im);
  for (let j = 1; j < values.length - 1; j++) {
    const z = Complex.from(values[j]);
    re += z.re;
    im += z.im;
  }
  return new Complex(re * dx, im * dx);
}

/**
 * Integrasi kompleks Aturan Simpson 1/3 Komposit.
 * @param {Array<number|Complex>} values Sampel pada grid seragam (jumlah titik ganjil >= 3).
 * @param {number} dx Jarak langkah.
 * @returns {Complex} Nilai integral.
 */
function integrateSimpsonComplex(values, dx) {
  validatePositive(dx, "dx");
  const m = values.length - 1;
  if (m < 2 || m % 2 !== 0) {
    throw new Error("Simpson 1/3 membutuhkan jumlah subinterval genap >= 2.");
  }
  const z0 = Complex.from(values[0]);
  const zm = Complex.from(values[m]);
  let reEnd = z0.re + zm.re;
  let imEnd = z0.im + zm.im;
  let reOdd = 0.0, imOdd = 0.0;
  let reEven = 0.0, imEven = 0.0;
  for (let j = 1; j < m; j++) {
    const z = Complex.from(values[j]);
    if (j % 2 === 1) {
      reOdd += z.re;
      imOdd += z.im;
    } else {
      reEven += z.re;
      imEven += z.im;
    }
  }
  const s = dx / 3.0;
  return new Complex(s * (reEnd + 4.0 * reOdd + 2.0 * reEven), s * (imEnd + 4.0 * imOdd + 2.0 * imEven));
}

/**
 * Menghitung Forward CFT secara numerik pada vektor frekuensi xiValues.
 *
 * RUMUS MATEMATIS:
 *   F(xi) = integral_{t_min}^{t_max} f(t) * exp(-i * 2 * pi * xi * t) dt
 *
 * @param {function(number): (number|Complex)|Array<number|Complex>} source Fungsi f(t) atau larik sampel.
 * @param {number[]} xiValues Larik frekuensi xi.
 * @param {number[]} tGrid Grid waktu seragam.
 * @param {string} [method="simpson"] Metode integrasi ("simpson" atau "trapezoid").
 * @returns {Complex[]} Spektrum F(xi).
 */
function cftNumerical(source, xiValues, tGrid, method = "simpson") {
  const mode = String(method).trim().toLowerCase();
  if (mode !== "simpson" && mode !== "trapezoid") {
    throw new Error(`Metode integrasi tidak dikenal: '${method}'.`);
  }
  const m = tGrid.length - 1;
  if (m < 2 || (mode === "simpson" && m % 2 !== 0)) {
    throw new Error("Grid tidak memenuhi syarat kuadratur.");
  }
  const dt = tGrid[1] - tGrid[0];
  const samples = typeof source === "function" ? tGrid.map((t) => Complex.from(source(t))) : source.map(Complex.from);
  const scale = mode === "simpson" ? dt / 3.0 : dt;
  const weighted = samples.map((s, j) => {
    let w = 1.0;
    if (mode === "simpson") {
      w = j === 0 || j === m ? 1.0 : j % 2 === 1 ? 4.0 : 2.0;
    } else {
      w = j === 0 || j === m ? 0.5 : 1.0;
    }
    return s.scale(w);
  });

  const twoPi = 2.0 * Math.PI;
  return xiValues.map((xi) => {
    let re = 0.0;
    let im = 0.0;
    const factor = -twoPi * xi;
    for (let j = 0; j <= m; j++) {
      const theta = factor * tGrid[j];
      const c = Math.cos(theta);
      const s = Math.sin(theta);
      const ws = weighted[j];
      re += ws.re * c - ws.im * s;
      im += ws.re * s + ws.im * c;
    }
    return new Complex(re * scale, im * scale);
  });
}

/**
 * Menghitung Inverse CFT secara numerik pada vektor waktu tValues.
 *
 * RUMUS MATEMATIS:
 *   f(t) = integral_{xi_min}^{xi_max} F(xi) * exp(+i * 2 * pi * xi * t) dxi
 *
 * @param {function(number): (number|Complex)|Array<number|Complex>} source Fungsi F(xi) atau larik sampel.
 * @param {number[]} tValues Larik titik waktu t.
 * @param {number[]} xiGrid Grid frekuensi seragam.
 * @param {string} [method="simpson"] Metode integrasi ("simpson" atau "trapezoid").
 * @returns {Complex[]} Sinyal rekonstruksi f(t).
 */
function icftNumerical(source, tValues, xiGrid, method = "simpson") {
  const mode = String(method).trim().toLowerCase();
  const m = xiGrid.length - 1;
  if (m < 2 || (mode === "simpson" && m % 2 !== 0)) {
    throw new Error("Grid tidak memenuhi syarat kuadratur.");
  }
  const dxi = xiGrid[1] - xiGrid[0];
  const samples = typeof source === "function" ? xiGrid.map((x) => Complex.from(source(x))) : source.map(Complex.from);
  const scale = mode === "simpson" ? dxi / 3.0 : dxi;
  const weighted = samples.map((s, j) => {
    let w = 1.0;
    if (mode === "simpson") {
      w = j === 0 || j === m ? 1.0 : j % 2 === 1 ? 4.0 : 2.0;
    } else {
      w = j === 0 || j === m ? 0.5 : 1.0;
    }
    return s.scale(w);
  });

  const twoPi = 2.0 * Math.PI;
  return tValues.map((t) => {
    let re = 0.0;
    let im = 0.0;
    const factor = twoPi * t;
    for (let j = 0; j <= m; j++) {
      const theta = factor * xiGrid[j];
      const c = Math.cos(theta);
      const s = Math.sin(theta);
      const ws = weighted[j];
      re += ws.re * c - ws.im * s;
      im += ws.re * s + ws.im * c;
    }
    return new Complex(re * scale, im * scale);
  });
}

// --- Empat Pasangan CFT Analitis Eksak ---
function gaussianPulse(t, alpha = 1.0) {
  const a = validatePositive(alpha, "alpha");
  return Math.exp(-a * t * t);
}

function gaussianCftExact(xi, alpha = 1.0) {
  const a = validatePositive(alpha, "alpha");
  return new Complex(Math.sqrt(Math.PI / a) * Math.exp(-(Math.PI * Math.PI * xi * xi) / a), 0.0);
}

function rectPulse(t, width = 1.0) {
  const T = validatePositive(width, "width");
  const absT = Math.abs(t);
  const halfT = 0.5 * T;
  if (Math.abs(absT - halfT) <= 1e-12 * T) return 0.5;
  return absT < halfT ? 1.0 : 0.0;
}

function rectCftExact(xi, width = 1.0) {
  const T = validatePositive(width, "width");
  const arg = Math.PI * T * xi;
  if (Math.abs(arg) < 1e-15) return new Complex(T, 0.0);
  return new Complex(T * (Math.sin(arg) / arg), 0.0);
}

function expDecayOneSided(t, decay = 1.0) {
  const a = validatePositive(decay, "decay");
  if (Math.abs(t) <= 1e-14) return 0.5;
  return t < 0.0 ? 0.0 : Math.exp(-a * t);
}

function expDecayOneSidedCftExact(xi, decay = 1.0) {
  const a = validatePositive(decay, "decay");
  const w = 2.0 * Math.PI * xi;
  const denom = a * a + w * w;
  return new Complex(a / denom, -w / denom);
}

function expDecayTwoSided(t, decay = 1.0) {
  const a = validatePositive(decay, "decay");
  return Math.exp(-a * Math.abs(t));
}

function expDecayTwoSidedCftExact(xi, decay = 1.0) {
  const a = validatePositive(decay, "decay");
  const w = 2.0 * Math.PI * xi;
  return new Complex((2.0 * a) / (a * a + w * w), 0.0);
}

/**
 * Konvolusi kontinu numerik: (f * g)(t) = integral f(tau) * g(t - tau) dtau.
 */
function convolveContinuous(fFunc, gFunc, tValues, tauGrid, method = "simpson") {
  const dtau = tauGrid[1] - tauGrid[0];
  const fTau = tauGrid.map((tau) => Complex.from(fFunc(tau)));
  const integrator = method === "simpson" ? integrateSimpsonComplex : integrateTrapezoidComplex;
  return tValues.map((t) => {
    const integrand = tauGrid.map((tau, j) => fTau[j].mul(Complex.from(gFunc(t - tau))));
    return integrator(integrand, dtau);
  });
}

/**
 * Memverifikasi Teorema Plancherel: integral |f(t)|^2 dt == integral |F(xi)|^2 dxi.
 */
function verifyPlancherel(tGrid, fSamples, xiGrid, fHatSamples, method = "simpson") {
  const integrator = method === "simpson" ? integrateSimpsonComplex : integrateTrapezoidComplex;
  const dt = tGrid[1] - tGrid[0];
  const dxi = xiGrid[1] - xiGrid[0];
  const eTime = integrator(fSamples.map((v) => Complex.from(v).abs() ** 2), dt).re;
  const eFreq = integrator(fHatSamples.map((v) => Complex.from(v).abs() ** 2), dxi).re;
  const absDiff = Math.abs(eTime - eFreq);
  return {
    timeEnergy: eTime,
    freqEnergy: eFreq,
    absDiff,
    relativeError: eTime > 0.0 ? absDiff / eTime : 0.0,
  };
}

/** Menghitung MSE, RMSE, dan galat maksimum absolut antara dua vektor kompleks. */
function computeErrorMetrics(approx, reference) {
  let sumSq = 0.0;
  let maxErr = 0.0;
  for (let i = 0; i < approx.length; i++) {
    const d = Complex.from(approx[i]).sub(Complex.from(reference[i])).abs();
    sumSq += d * d;
    if (d > maxErr) maxErr = d;
  }
  const mse = sumSq / approx.length;
  return { mse, rmse: Math.sqrt(mse), maxAbsError: maxErr };
}

module.exports = {
  Complex,
  uniformGrid,
  integrateTrapezoidComplex,
  integrateSimpsonComplex,
  cftNumerical,
  icftNumerical,
  gaussianPulse,
  gaussianCftExact,
  rectPulse,
  rectCftExact,
  expDecayOneSided,
  expDecayOneSidedCftExact,
  expDecayTwoSided,
  expDecayTwoSidedCftExact,
  convolveContinuous,
  verifyPlancherel,
  computeErrorMetrics,
};
