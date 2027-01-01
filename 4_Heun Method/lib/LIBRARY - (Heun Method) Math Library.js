/**
 * Library Matematis Mandiri: Metode Heun (Runge-Kutta Orde 2 / Prediktor-Korektor).
 *
 * Menyediakan solver numerik mandiri untuk PDB skalar dan sistem PDB vektor
 * menggunakan Metode Heun, Heun Iteratif, RK2 Umum, pembanding Euler Eksplisit,
 * solusi eksak osilator harmonik teredam untuk 3 rezim redaman, energi mekanik,
 * metrik galat, serta estimasi orde konvergensi.
 *
 * RUMUS MATEMATIS:
 * - Metode Heun Skalar:
 *     k1 = f(t_n, y_n)
 *     y_pred = y_n + h * k1
 *     k2 = f(t_n + h, y_pred)
 *     y_{n+1} = y_n + (h / 2) * (k1 + k2)
 * - Sistem Osilator Harmonik Teredam (m * x'' + b * x' + k * x = 0):
 *     dx/dt = v
 *     dv/dt = -(b / m) * v - (k / m) * x
 * - Diskriminan Redaman: Delta = b^2 - 4 * m * k
 */

"use strict";

/**
 * Memvalidasi parameter interval integrasi dan ukuran langkah h.
 * @param {number} t0 Waktu awal.
 * @param {number} tEnd Waktu akhir.
 * @param {number} h Ukuran langkah positif.
 */
function validateInterval(t0, tEnd, h) {
  if (!(h > 0)) {
    throw new Error(`Ukuran langkah h harus positif, diterima h=${h}`);
  }
  if (!(tEnd > t0)) {
    throw new Error(`Waktu akhir tEnd harus > t0, diterima t0=${t0}, tEnd=${tEnd}`);
  }
}

/**
 * Menyusun grid waktu deterministik dari t0 hingga tEnd dengan langkah h.
 * @param {number} t0 Waktu awal.
 * @param {number} tEnd Waktu akhir.
 * @param {number} h Ukuran langkah.
 * @returns {number[]} Array titik waktu.
 */
function buildTimeGrid(t0, tEnd, h) {
  validateInterval(t0, tEnd, h);
  const nSteps = Math.max(1, Math.ceil((tEnd - t0) / h - 1e-12));
  const ts = [t0];
  for (let i = 1; i < nSteps; i += 1) {
    ts.push(t0 + i * h);
  }
  ts.push(tEnd);
  return ts;
}

/**
 * Satu langkah Metode Euler Eksplisit (pembanding orde 1).
 * RUMUS MATEMATIS: y_{n+1} = y_n + h * f(t_n, y_n)
 */
function eulerExplicitStep(f, t, y, h) {
  if (!(h > 0)) {
    throw new Error("Ukuran langkah h harus positif.");
  }
  return y + h * f(t, y);
}

/**
 * Satu langkah Metode Heun skalar (Prediktor-Korektor orde 2).
 * RUMUS MATEMATIS:
 *   k1 = f(t_n, y_n)
 *   y_pred = y_n + h * k1
 *   k2 = f(t_n + h, y_pred)
 *   y_{n+1} = y_n + 0.5 * h * (k1 + k2)
 */
function heunScalarStep(f, t, y, h) {
  if (!(h > 0)) {
    throw new Error("Ukuran langkah h harus positif.");
  }
  const k1 = f(t, y);
  const yPred = y + h * k1;
  const k2 = f(t + h, yPred);
  return y + 0.5 * h * (k1 + k2);
}

/**
 * Satu langkah Metode Heun Iteratif hingga |y^{(j+1)} - y^{(j)}| < tol.
 */
function heunIterativeStep(f, t, y, h, tol = 1e-10, maxIter = 50) {
  if (!(h > 0)) {
    throw new Error("Ukuran langkah h harus positif.");
  }
  const k1 = f(t, y);
  let yCurr = y + h * k1;
  let iterations = 0;

  for (let j = 1; j <= maxIter; j += 1) {
    const k2 = f(t + h, yCurr);
    const yNext = y + 0.5 * h * (k1 + k2);
    iterations = j;
    if (Math.abs(yNext - yCurr) < tol) {
      return { yNext, iterations };
    }
    yCurr = yNext;
  }
  return { yNext: yCurr, iterations };
}

/**
 * Menyelesaikan PDB skalar dengan Metode Euler Eksplisit.
 */
function solveOdeEuler(f, t0, y0, tEnd, h) {
  const ts = buildTimeGrid(t0, tEnd, h);
  const ys = [y0];
  let y = y0;
  for (let i = 0; i < ts.length - 1; i += 1) {
    y = eulerExplicitStep(f, ts[i], y, ts[i + 1] - ts[i]);
    ys.push(y);
  }
  return { ts, ys };
}

/**
 * Menyelesaikan PDB skalar dengan Metode Heun standar.
 */
function solveOdeHeun(f, t0, y0, tEnd, h) {
  const ts = buildTimeGrid(t0, tEnd, h);
  const ys = [y0];
  let y = y0;
  for (let i = 0; i < ts.length - 1; i += 1) {
    y = heunScalarStep(f, ts[i], y, ts[i + 1] - ts[i]);
    ys.push(y);
  }
  return { ts, ys };
}

/**
 * Menyelesaikan PDB skalar dengan Metode Heun Iteratif.
 */
function solveOdeHeunIterative(f, t0, y0, tEnd, h, tol = 1e-10, maxIter = 50) {
  const ts = buildTimeGrid(t0, tEnd, h);
  const ys = [y0];
  const iters = [];
  let y = y0;
  for (let i = 0; i < ts.length - 1; i += 1) {
    const res = heunIterativeStep(f, ts[i], y, ts[i + 1] - ts[i], tol, maxIter);
    y = res.yNext;
    ys.push(y);
    iters.push(res.iterations);
  }
  return { ts, ys, iters };
}

/**
 * Satu langkah Metode Heun untuk sistem PDB vektor y' = f(t, y).
 */
function heunSystemStep(fSys, t, y, h) {
  if (!(h > 0)) {
    throw new Error("Ukuran langkah h harus positif.");
  }
  const k1 = fSys(t, y);
  const yPred = y.map((val, idx) => val + h * k1[idx]);
  const k2 = fSys(t + h, yPred);
  return y.map((val, idx) => val + 0.5 * h * (k1[idx] + k2[idx]));
}

/**
 * Menyelesaikan sistem PDB vektor dengan Metode Heun standar.
 */
function solveSystemHeun(fSys, t0, y0, tEnd, h) {
  const ts = buildTimeGrid(t0, tEnd, h);
  let y = y0.slice();
  const ys = [y.slice()];
  for (let i = 0; i < ts.length - 1; i += 1) {
    y = heunSystemStep(fSys, ts[i], y, ts[i + 1] - ts[i]);
    ys.push(y.slice());
  }
  return { ts, ys };
}

/**
 * Model sistem PDB osilator harmonik teredam: [dx/dt, dv/dt].
 */
function dampedOscillatorOde(_t, state, m, k, b) {
  if (!(m > 0) || !(k > 0) || b < 0) {
    throw new Error("Parameter osilator tidak valid (m > 0, k > 0, b >= 0).");
  }
  const [x, v] = state;
  return [v, -(b / m) * v - (k / m) * x];
}

/**
 * Mengklasifikasikan rezim redaman berdasarkan Delta = b^2 - 4*m*k.
 */
function classifyDampingRegime(m, k, b, tol = 1e-12) {
  if (!(m > 0) || !(k > 0) || b < 0) {
    throw new Error("Parameter osilator tidak valid (m > 0, k > 0, b >= 0).");
  }
  const discriminant = b * b - 4.0 * m * k;
  const scale = Math.max(1.0, 4.0 * m * k);
  if (Math.abs(discriminant) <= tol * scale) {
    return { regime: "critically_damped", discriminant: 0.0 };
  }
  if (discriminant < 0.0) {
    return { regime: "underdamped", discriminant };
  }
  return { regime: "overdamped", discriminant };
}

/**
 * Solusi analitik eksak osilator harmonik teredam untuk ketiga rezim redaman.
 */
function exactDampedOscillator(t, x0, v0, m, k, b) {
  const { regime, discriminant } = classifyDampingRegime(m, k, b);
  const gamma = b / (2.0 * m);

  if (regime === "underdamped") {
    const omegaD = Math.sqrt(k / m - gamma * gamma);
    const aCoef = x0;
    const bCoef = (v0 + gamma * x0) / omegaD;
    const decay = Math.exp(-gamma * t);
    const cosWt = Math.cos(omegaD * t);
    const sinWt = Math.sin(omegaD * t);
    const x = decay * (aCoef * cosWt + bCoef * sinWt);
    const v =
      decay *
      ((-gamma * aCoef + omegaD * bCoef) * cosWt +
        (-gamma * bCoef - omegaD * aCoef) * sinWt);
    return { x, v, regime };
  }

  if (regime === "critically_damped") {
    const aCoef = x0;
    const bCoef = v0 + gamma * x0;
    const decay = Math.exp(-gamma * t);
    const x = (aCoef + bCoef * t) * decay;
    const v = (bCoef - gamma * (aCoef + bCoef * t)) * decay;
    return { x, v, regime };
  }

  const sqrtDelta = Math.sqrt(discriminant);
  const r1 = (-b + sqrtDelta) / (2.0 * m);
  const r2 = (-b - sqrtDelta) / (2.0 * m);
  const c1 = (v0 - r2 * x0) / (r1 - r2);
  const c2 = (r1 * x0 - v0) / (r1 - r2);
  const e1 = Math.exp(r1 * t);
  const e2 = Math.exp(r2 * t);
  return {
    x: c1 * e1 + c2 * e2,
    v: c1 * r1 * e1 + c2 * r2 * e2,
    regime,
  };
}

/**
 * Energi mekanik total E(t) = 0.5*m*v^2 + 0.5*k*x^2.
 */
function mechanicalEnergy(x, v, m, k) {
  return 0.5 * m * v * v + 0.5 * k * x * x;
}

/**
 * Mengestimasi orde konvergensi empiris p dari array ukuran langkah dan galat.
 */
function estimateConvergenceOrder(hs, errors) {
  if (hs.length < 2 || hs.length !== errors.length) {
    throw new Error("Butuh minimal 2 pasang (h, error) dengan panjang yang sama.");
  }
  const pairwise = [];
  for (let i = 0; i < hs.length - 1; i += 1) {
    const p = Math.log(errors[i] / errors[i + 1]) / Math.log(hs[i] / hs[i + 1]);
    pairwise.push(p);
  }
  const meanOrder = pairwise.reduce((acc, v) => acc + v, 0) / pairwise.length;
  return { pairwise, meanOrder };
}

module.exports = {
  eulerExplicitStep,
  heunScalarStep,
  heunIterativeStep,
  solveOdeEuler,
  solveOdeHeun,
  solveOdeHeunIterative,
  heunSystemStep,
  solveSystemHeun,
  dampedOscillatorOde,
  classifyDampingRegime,
  exactDampedOscillator,
  mechanicalEnergy,
  estimateConvergenceOrder,
};
