// Custom Principal Component Analysis Math Library (Node.js)
const assert = require("assert");

function centerMatrix(X) {
  const n = X.length;
  const d = X[0].length;
  const means = Array.from({ length: d }, (_, j) => X.reduce((s, r) => s + r[j], 0) / n);
  return { centered: X.map((r) => r.map((v, j) => v - means[j])), means };
}

function covarianceMatrix(X) {
  const { centered } = centerMatrix(X);
  const n = centered.length;
  const d = centered[0].length;
  const cov = Array.from({ length: d }, () => new Array(d).fill(0));
  for (let i = 0; i < d; i++) {
    for (let j = i; j < d; j++) {
      let sum = 0;
      for (let r = 0; r < n; r++) sum += centered[r][i] * centered[r][j];
      cov[i][j] = cov[j][i] = sum / (n - 1);
    }
  }
  return cov;
}

function powerIteration(M, maxIter = 200) {
  let v = new Array(M.length).fill(1 / Math.sqrt(M.length));
  let lambda = 0;
  for (let it = 0; it < maxIter; it++) {
    const Mv = M.map((row) => row.reduce((s, a, j) => s + a * v[j], 0));
    const norm = Math.hypot(...Mv);
    v = Mv.map((val) => val / norm);
    lambda = v.reduce((s, vi, i) => s + vi * M[i].reduce((r, a, j) => r + a * v[j], 0), 0);
  }
  return { eigenvalue: lambda, eigenvector: v };
}

if (require.main === module) {
  const X = [[1, 2], [2, 4], [3, 6], [4, 8]];
  const cov = covarianceMatrix(X);
  const { eigenvalue, eigenvector } = powerIteration(cov);
  assert(Math.abs(eigenvalue - 8.3333333) < 1e-4, "Top eigenvalue mismatch");
  assert(Math.abs(Math.abs(eigenvector[1] / eigenvector[0]) - 2) < 1e-4, "PC1 direction mismatch");
  console.log(`[PASS] JS PCA Math Library | Top Eigenvalue=${eigenvalue.toFixed(4)}, Dir=[${eigenvector.map((x) => x.toFixed(3)).join(", ")}]`);
}

module.exports = { centerMatrix, covarianceMatrix, powerIteration };
