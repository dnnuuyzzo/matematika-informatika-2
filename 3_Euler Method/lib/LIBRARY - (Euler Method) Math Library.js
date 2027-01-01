/**
 * LIBRARY - (Euler Method) Math Library.js
 * Pustaka matematis mandiri Metode Euler Eksplisit & Symplectic untuk Gerak Pegas (Node.js).
 *
 * RUMUS MATEMATIS:
 * - Euler Eksplisit Skalar : y_{i+1} = y_i + h * f(t_i, y_i)
 * - Gerak Pegas Euler      : x_{i+1} = x_i + h * v_i, v_{i+1} = v_i + h * a_i, a_{i+1} = -(k/m) * x_{i+1}
 * - Solusi Eksak Pegas     : x(t) = x_0 * cos(sqrt(k/m) * t)
 * - Energi Mekanik         : E(t) = 0.5 * m * v^2 + 0.5 * k * x^2
 */

/** Menyelesaikan PDB skalar dy/dt = f(t, y) dengan Metode Euler Eksplisit. */
function solveOdeEuler(f, t0, y0, tEnd, h) {
  if (h <= 0 || tEnd <= t0) throw new Error("Parameter h dan rentang waktu harus valid.");
  const nSteps = Math.floor((tEnd - t0) / h + 1e-12);
  const ts = [t0];
  const ys = [y0];
  let t = t0;
  let y = y0;
  for (let i = 0; i < nSteps; i += 1) {
    y = y + h * f(t, y);
    t = t + h;
    ts.push(t);
    ys.push(y);
  }
  return { t: ts, y: ys };
}

/** Mensimulasikan gerak pegas dengan Metode Euler Eksplisit. */
function solveSpringEuler(k = 10.0, m = 0.1, x0 = 0.2, v0 = 0.0, tMax = 2 * Math.PI, h = 0.001) {
  if (k <= 0 || m <= 0 || h <= 0) throw new Error("Parameter k, m, dan h harus positif.");
  const nSteps = Math.floor(tMax / h);
  let t = 0.0;
  let x = x0;
  let v = v0;
  let a = -(k / m) * x;

  const ts = [t];
  const xs = [x];
  const vs = [v];
  for (let i = 0; i < nSteps; i += 1) {
    x = x + h * v;
    v = v + h * a;
    a = -(k / m) * x;
    t = t + h;
    ts.push(t);
    xs.push(x);
    vs.push(v);
  }
  return { t: ts, x: xs, v: vs };
}

/** Mensimulasikan gerak pegas dengan Euler Semi-Implisit (Symplectic). */
function solveSpringSymplectic(k = 10.0, m = 0.1, x0 = 0.2, v0 = 0.0, tMax = 2 * Math.PI, h = 0.001) {
  const nSteps = Math.floor(tMax / h);
  let t = 0.0;
  let x = x0;
  let v = v0;

  const ts = [t];
  const xs = [x];
  const vs = [v];
  for (let i = 0; i < nSteps; i += 1) {
    const a = -(k / m) * x;
    v = v + h * a;
    x = x + h * v;
    t = t + h;
    ts.push(t);
    xs.push(x);
    vs.push(v);
  }
  return { t: ts, x: xs, v: vs };
}

/** Menghitung solusi analitik eksak gerak pegas x(t) = x0 * cos(omega * t). */
function springExactX(ts, k = 10.0, m = 0.1, x0 = 0.2) {
  const omega = Math.sqrt(k / m);
  return ts.map((t) => x0 * Math.cos(omega * t));
}

/** Menghitung RMSE antara barisan eksak dan numerik. */
function computeRmse(yTrue, yPred) {
  const mse = yTrue.reduce((acc, yt, i) => acc + (yt - yPred[i]) ** 2, 0) / yTrue.length;
  return Math.sqrt(mse);
}

module.exports = {
  solveOdeEuler,
  solveSpringEuler,
  solveSpringSymplectic,
  springExactX,
  computeRmse,
};
