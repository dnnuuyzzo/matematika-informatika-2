"use strict";

function triangleArea(p1, p2, p3) {
  return 0.5 * Math.abs((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p3[0] - p1[0]) * (p2[1] - p1[1]));
}

function solveLinearGauss(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row.map(Number), Number(b[i])]);
  for (let i = 0; i < n; i += 1) {
    let piv = i;
    for (let r = i + 1; r < n; r += 1) {
      if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
    }
    [M[i], M[piv]] = [M[piv], M[i]];
    for (let r = i + 1; r < n; r += 1) {
      const f = M[r][i] / M[i][i];
      for (let c = i; c <= n; c += 1) M[r][c] -= f * M[i][c];
    }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i -= 1) {
    let s = 0;
    for (let j = i + 1; j < n; j += 1) s += M[i][j] * x[j];
    x[i] = (M[i][n] - s) / M[i][i];
  }
  return x;
}

if (require.main === module) {
  const area = triangleArea([0, 0], [1, 0], [0, 1]);
  const x = solveLinearGauss([[4, 1], [1, 3]], [5, 5]);
  if (Math.abs(area - 0.5) > 1e-9 || Math.abs(x[0] - 10 / 11) > 1e-9) {
    throw new Error("Verifikasi FEM JS gagal.");
  }
  console.log(`[PASS] JS Finite Element Method Math Library | area=${area}, x=[${x.map((v) => v.toFixed(4)).join(", ")}]`);
}

module.exports = { triangleArea, solveLinearGauss };
