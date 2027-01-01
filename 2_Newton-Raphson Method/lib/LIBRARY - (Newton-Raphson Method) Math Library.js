/**
 * LIBRARY - (Newton-Raphson Method) Math Library.js
 * Pustaka matematis mandiri Metode Newton-Raphson dan Analisis Suku Bunga Kredit (Node.js).
 *
 * RUMUS MATEMATIS:
 * - Iterasi Newton-Raphson : x_{k+1} = x_k - f(x_k) / f'(x_k)
 * - Fungsi Anuitas Kredit  : f(j)  = 1 - (1 + j)^(-n) - (PV / C) * j = 0
 * - Turunan Pertama        : f'(j) = n * (1 + j)^(-n - 1) - (PV / C)
 * - Tebakan Awal           : j_0   = (1 - (PV / (n * C))^2) / (PV / C)
 * - Bunga Efektif Tahunan  : i     = (1 + j)^12 - 1
 */

/** Menghitung nilai fungsi anuitas f(j) = 1 - (1 + j)^(-n) - (PV / C) * j. */
function annuityFunction(j, pv, payment, nMonths) {
  if (pv <= 0 || payment <= 0 || nMonths <= 0) {
    throw new Error("Pokok kredit, cicilan, dan tenor harus positif.");
  }
  return 1.0 - Math.pow(1.0 + j, -nMonths) - (pv / payment) * j;
}

/** Menghitung turunan pertama f'(j) = n * (1 + j)^(-n - 1) - (PV / C). */
function annuityDerivative(j, pv, payment, nMonths) {
  return nMonths * Math.pow(1.0 + j, -nMonths - 1) - pv / payment;
}

/** Menghitung tebakan awal suku bunga bulanan j_0. */
function annuityInitialGuess(pv, payment, nMonths) {
  const ratio = pv / payment;
  return (1.0 - Math.pow(ratio / nMonths, 2)) / ratio;
}

/** Mengonversi bunga bulanan j ke bunga efektif tahunan i = (1 + j)^12 - 1. */
function effectiveAnnualRate(jMonthly, periodsPerYear = 12) {
  return Math.pow(1.0 + jMonthly, periodsPerYear) - 1.0;
}

/** Mencari akar persamaan f(x) = 0 dengan metode Newton-Raphson. */
function newtonRaphsonRoot(f, df, x0, tol = 1e-6, maxIter = 100) {
  let x = x0;
  const history = [];

  for (let k = 0; k < maxIter; k += 1) {
    const fx = f(x);
    const dfx = df(x);
    if (Math.abs(dfx) < 1e-14) {
      throw new Error("Turunan terlalu dekat dengan nol.");
    }
    const xNext = x - fx / dfx;
    const diff = Math.abs(xNext - x);
    history.push({ iterasi: k, x: x, fx: fx, dfx: dfx, perubahan: diff });
    x = xNext;
    if (diff < tol) {
      return { root: x, iterations: history.length, history };
    }
  }
  throw new Error("Newton-Raphson tidak konvergen.");
}

/** Menghitung suku bunga bulanan dan efektif tahunan dari skema kredit. */
function solveCreditInterest(pv, payment, nMonths, j0 = null, tol = 1e-5) {
  const guess = j0 !== null ? j0 : annuityInitialGuess(pv, payment, nMonths);
  const res = newtonRaphsonRoot(
    (j) => annuityFunction(j, pv, payment, nMonths),
    (j) => annuityDerivative(j, pv, payment, nMonths),
    guess,
    tol,
    100
  );
  return {
    bungaBulanan: res.root,
    bungaTahunan: effectiveAnnualRate(res.root, 12),
    iterations: res.iterations,
  };
}

module.exports = {
  annuityFunction,
  annuityDerivative,
  annuityInitialGuess,
  effectiveAnnualRate,
  newtonRaphsonRoot,
  solveCreditInterest,
};
