"use strict";

function periksaDominanDiagonal(A) {
  return A.every((row, i) => {
    const diag = Math.abs(row[i]);
    const offDiag = row.reduce((acc, v, j) => (j === i ? acc : acc + Math.abs(v)), 0);
    return diag > offDiag;
  });
}

function iterasiJacobi(A, b, tol = 1e-6, maxIter = 100) {
  const n = A.length;
  let x = new Array(n).fill(0);
  let iter = 0;
  for (let k = 0; k < maxIter; k += 1) {
    iter += 1;
    const xBaru = new Array(n).fill(0);
    for (let i = 0; i < n; i += 1) {
      let sigma = 0;
      for (let j = 0; j < n; j += 1) {
        if (j !== i) sigma += A[i][j] * x[j];
      }
      xBaru[i] = (b[i] - sigma) / A[i][i];
    }
    const err = Math.sqrt(xBaru.reduce((acc, v, i) => acc + (v - x[i]) ** 2, 0));
    x = xBaru;
    if (err < tol) break;
  }
  return { x, iter };
}

if (require.main === module) {
  const A = [[4, 1], [1, 3]];
  const b = [5, 5];
  const { x, iter } = iterasiJacobi(A, b, 1e-7, 100);
  const res = Math.max(...A.map((r, i) => Math.abs(r.reduce((acc, v, j) => acc + v * x[j], 0) - b[i])));
  if (!periksaDominanDiagonal(A) || res > 1e-5) {
    throw new Error(`Verifikasi Jacobi JS gagal: residu=${res}`);
  }
  console.log(`[PASS] JS Iterasi Jacobi Math Library | x=[${x.map((v) => v.toFixed(4)).join(", ")}], iter=${iter}`);
}

module.exports = { periksaDominanDiagonal, iterasiJacobi };
