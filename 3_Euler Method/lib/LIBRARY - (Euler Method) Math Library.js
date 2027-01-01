/**
 * Pustaka Matematika Inti untuk Metode Euler pada Persamaan Diferensial Biasa (Node.js / JS).
 *
 * Menyediakan solver Euler Eksplisit (Forward Euler), Euler Implisit (Backward Euler
 * melalui Newton-Raphson), Euler Termodifikasi (pembanding ringan; pembahasan lengkap
 * di 3_Heun Method), solver sistem PDB vektor 2D/ND, metrik galat, dan estimasi orde
 * konvergensi log-log.
 *
 * RUMUS MATEMATIS UTAMA:
 * - Forward Euler  : y_{n+1} = y_n + h * f(x_n, y_n)          [galat lokal O(h^2), global O(h)]
 * - Backward Euler : y_{n+1} = y_n + h * f(x_{n+1}, y_{n+1})  [A-stable via Newton-Raphson]
 * - Sistem Vektor  : y_{n+1} = y_n + h * f(x_n, y_n)
 * - Orde Empiris p : ln E(h) ≈ ln C + p * ln(h)
 */

const assert = require("assert");

/**
 * Melakukan satu langkah Metode Euler Eksplisit (Forward Euler).
 * RUMUS MATEMATIS: y_{n+1} = y_n + h * f(x_n, y_n)
 */
function eulerExplicitStep(f, x, y, h) {
  if (!(h > 0)) throw new RangeError("Ukuran langkah h harus positif (> 0).");
  return y + h * f(x, y);
}

/**
 * Melakukan satu langkah Metode Euler Implisit (Backward Euler) via Newton-Raphson.
 * RUMUS MATEMATIS:
 *   g(u) = u - y_n - h * f(x_{n+1}, u) = 0
 *   u_{k+1} = u_k - g(u_k) / (1 - h * df/dy(x_{n+1}, u_k))
 */
function eulerBackwardStep(f, x, y, h, maxIter = 30, tol = 1e-10) {
  if (!(h > 0)) throw new RangeError("Ukuran langkah h harus positif (> 0).");
  const xNext = x + h;
  let yNext = y + h * f(x, y);
  const eps = 1e-6;

  for (let k = 0; k < maxIter; k += 1) {
    const g = yNext - y - h * f(xNext, yNext);
    if (Math.abs(g) < tol) break;
    const dfDy = (f(xNext, yNext + eps) - f(xNext, yNext - eps)) / (2.0 * eps);
    const dg = 1.0 - h * dfDy;
    if (Math.abs(dg) < 1e-12) break;
    yNext -= g / dg;
  }
  return yNext;
}

/**
 * Melakukan satu langkah Metode Euler Termodifikasi (pembanding ringan orde 2;
 * bahasan penuh prediktor-korektor tersedia di folder 3_Heun Method).
 * RUMUS MATEMATIS: k1 = f(x, y), k2 = f(x + h, y + h*k1), y_{n+1} = y + 0.5*h*(k1 + k2)
 */
function eulerModifiedStep(f, x, y, h) {
  if (!(h > 0)) throw new RangeError("Ukuran langkah h harus positif (> 0).");
  const k1 = f(x, y);
  const k2 = f(x + h, y + h * k1);
  return y + 0.5 * h * (k1 + k2);
}

/**
 * Menyelesaikan PDB skalar dy/dx = f(x, y) pada [x0, xEnd] menggunakan metode Euler.
 * Mendukung mode: "explicit", "backward", "modified" (atau boolean modified untuk kompatibilitas).
 */
function solveEuler(f, x0, y0, xEnd, h, methodOrModified = "explicit") {
  if (!(h > 0)) throw new RangeError("Ukuran langkah h harus positif (> 0).");
  if (xEnd <= x0) throw new RangeError("xEnd harus lebih besar dari x0.");

  const method =
    typeof methodOrModified === "boolean"
      ? methodOrModified ? "modified" : "explicit"
      : String(methodOrModified).toLowerCase();

  const stepMap = {
    explicit: eulerExplicitStep,
    backward: eulerBackwardStep,
    modified: eulerModifiedStep,
  };
  if (!stepMap[method]) {
    throw new RangeError(`Metode Euler tidak dikenal: ${method}`);
  }

  const stepFn = stepMap[method];
  const nSteps = Math.max(1, Math.ceil((xEnd - x0) / h - 1e-12));
  const xs = [x0];
  const ys = [y0];
  let x = x0;
  let y = y0;

  for (let i = 0; i < nSteps; i += 1) {
    const hCurr = Math.min(h, xEnd - x);
    y = stepFn(f, x, y, hCurr);
    x += hCurr;
    xs.push(x);
    ys.push(y);
  }
  return { xs, ys };
}

/**
 * Menyelesaikan sistem PDB vektor dy/dx = fSys(x, y) memakai Euler Eksplisit / Modified.
 * RUMUS MATEMATIS: y_{n+1} = y_n + h * f(x_n, y_n)
 */
function solveSystemEuler(fSys, x0, y0, xEnd, h, modified = false) {
  if (!(h > 0) || xEnd <= x0 || !Array.isArray(y0) || y0.length === 0) {
    throw new RangeError("Parameter sistem PDB tidak valid.");
  }
  const nSteps = Math.max(1, Math.ceil((xEnd - x0) / h - 1e-12));
  const xs = [x0];
  let y = y0.slice();
  const ys = [y.slice()];
  let x = x0;

  for (let step = 0; step < nSteps; step += 1) {
    const hCurr = Math.min(h, xEnd - x);
    const k1 = fSys(x, y);
    if (modified) {
      const yPred = y.map((v, i) => v + hCurr * k1[i]);
      const k2 = fSys(x + hCurr, yPred);
      y = y.map((v, i) => v + 0.5 * hCurr * (k1[i] + k2[i]));
    } else {
      y = y.map((v, i) => v + hCurr * k1[i]);
    }
    x += hCurr;
    xs.push(x);
    ys.push(y.slice());
  }
  return { xs, ys };
}

/**
 * Menghitung metrik galat numerik (MAE, RMSE, maxError, finalError).
 */
function computeErrorMetrics(yTrue, yPred) {
  if (yTrue.length === 0 || yTrue.length !== yPred.length) {
    throw new RangeError("yTrue dan yPred harus tidak kosong dan panjangnya sama.");
  }
  const errs = yTrue.map((yt, i) => Math.abs(yt - yPred[i]));
  const n = errs.length;
  const mae = errs.reduce((a, b) => a + b, 0) / n;
  const rmse = Math.sqrt(errs.reduce((a, b) => a + b * b, 0) / n);
  return { mae, rmse, maxError: Math.max(...errs), finalError: errs[n - 1] };
}

/**
 * Mengestimasi orde konvergensi empiris p melalui regresi linear log-log.
 * RUMUS MATEMATIS: ln E(h) ≈ ln C + p * ln(h)
 */
function estimateConvergenceOrder(hs, errors) {
  const pairs = [];
  for (let i = 0; i < hs.length; i += 1) {
    if (hs[i] > 0 && errors[i] > 1e-15) {
      pairs.push([Math.log(hs[i]), Math.log(errors[i])]);
    }
  }
  if (pairs.length < 2) return Number.NaN;
  const mx = pairs.reduce((a, p) => a + p[0], 0) / pairs.length;
  const my = pairs.reduce((a, p) => a + p[1], 0) / pairs.length;
  const num = pairs.reduce((a, p) => a + (p[0] - mx) * (p[1] - my), 0);
  const den = pairs.reduce((a, p) => a + (p[0] - mx) ** 2, 0);
  return den > 1e-15 ? num / den : Number.NaN;
}

if (require.main === module) {
  const exact = Math.exp(-1);
  const resExp = solveEuler((_x, y) => -y, 0, 1, 1, 0.01, "explicit");
  const resBck = solveEuler((_x, y) => -y, 0, 1, 1, 0.01, "backward");
  const errExp = Math.abs(resExp.ys[resExp.ys.length - 1] - exact);
  const errBck = Math.abs(resBck.ys[resBck.ys.length - 1] - exact);
  assert(errExp < 0.005 && errBck < 0.005, "Akurasi Euler tidak terpenuhi");
  console.log(
    `[PASS] JS Euler Math Library | ExplicitErr=${errExp.toExponential(2)}, BackwardErr=${errBck.toExponential(2)}`
  );
}

module.exports = {
  eulerExplicitStep,
  eulerBackwardStep,
  eulerModifiedStep,
  solveEuler,
  solveSystemEuler,
  computeErrorMetrics,
  estimateConvergenceOrder,
};
