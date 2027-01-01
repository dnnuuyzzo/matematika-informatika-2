"use strict";

function iterasiGaussSeidel(A, b, tol = 1e-6, maxIter = 60) {
  const n = A.length;
  const x = new Array(n).fill(0);
  let iter = 0;
  for (let k = 0; k < maxIter; k += 1) {
    iter += 1;
    let maxDiff = 0;
    for (let i = 0; i < n; i += 1) {
      let sigma = 0;
      for (let j = 0; j < n; j += 1) {
        if (j !== i) sigma += A[i][j] * x[j];
      }
      const baru = (b[i] - sigma) / A[i][i];
      maxDiff = Math.max(maxDiff, Math.abs(baru - x[i]));
      x[i] = baru;
    }
    if (maxDiff < tol) break;
  }
  return { x, iter };
}

if (require.main === module) {
  const A = [[4, -1, 1], [-1, 3, -1], [1, -1, 2]];
  const b = [10, 15, 10];
  const { x, iter } = iterasiGaussSeidel(A, b, 1e-7, 60);
  const res = Math.max(...A.map((r, i) => Math.abs(r.reduce((acc, v, j) => acc + v * x[j], 0) - b[i])));
  if (res > 1e-5) throw new Error(`Residu terlalu besar: ${res}`);
  console.log(`[PASS] JS Gauss-Seidel Math Library | x=[${x.map((v) => v.toFixed(4)).join(", ")}], iter=${iter}`);
}

module.exports = { iterasiGaussSeidel };
