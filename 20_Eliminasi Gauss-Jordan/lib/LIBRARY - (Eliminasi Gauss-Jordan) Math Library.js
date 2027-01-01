"use strict";

function eliminasiGaussJordan(A, b, tol = 1e-12) {
  const m = A.length;
  const n = A[0].length;
  const M = A.map((row, i) => [...row.map(Number), Number(b[i])]);

  let r = 0;
  for (let c = 0; c < n && r < m; c += 1) {
    let pivotRow = r;
    for (let i = r + 1; i < m; i += 1) {
      if (Math.abs(M[i][c]) > Math.abs(M[pivotRow][c])) pivotRow = i;
    }
    if (Math.abs(M[pivotRow][c]) < tol) continue;
    if (pivotRow !== r) [M[r], M[pivotRow]] = [M[pivotRow], M[r]];

    const pivotVal = M[r][c];
    M[r] = M[r].map((v) => v / pivotVal);
    for (let i = 0; i < m; i += 1) {
      if (i !== r && Math.abs(M[i][c]) > tol) {
        const faktor = M[i][c];
        M[i] = M[i].map((v, j) => v - faktor * M[r][j]);
      }
    }
    r += 1;
  }
  return M;
}

function selesaikanSpl(A, b) {
  const M = eliminasiGaussJordan(A, b);
  return M.map((row) => row[row.length - 1]);
}

if (require.main === module) {
  const A = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]];
  const b = [8, -11, -3];
  const sol = selesaikanSpl(A, b);
  const eksak = [2, 3, -1];
  const err = Math.max(...sol.map((v, i) => Math.abs(v - eksak[i])));
  if (err > 1e-9) throw new Error(`Solusi tidak akurat: ${sol}`);
  console.log(`[PASS] JS Eliminasi Gauss-Jordan Math Library | solusi=[${sol.map((v) => v.toFixed(2)).join(", ")}]`);
}

module.exports = { eliminasiGaussJordan, selesaikanSpl };
