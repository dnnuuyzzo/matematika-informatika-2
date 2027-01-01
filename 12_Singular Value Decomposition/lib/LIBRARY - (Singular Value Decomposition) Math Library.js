// Custom Singular Value Decomposition Math Library (Node.js)
const assert = require("assert");

function transpose(A) {
  return A[0].map((_, j) => A.map((row) => row[j]));
}

function multiply(A, B) {
  const Bt = transpose(B);
  return A.map((row) => Bt.map((col) => row.reduce((s, v, k) => s + v * col[k], 0)));
}

function eigen2x2(M) {
  const [[a, b], [c, d]] = M;
  const tr = a + d;
  const disc = Math.sqrt(Math.max(0, tr * tr - 4 * (a * d - b * c)));
  const l1 = (tr + disc) / 2;
  const l2 = (tr - disc) / 2;
  const vec = (lam) => {
    const v = Math.abs(b) > 1e-12 ? [1, -(a - lam) / b] : [-(d - lam) / c, 1];
    const len = Math.hypot(v[0], v[1]);
    return [v[0] / len, v[1] / len];
  };
  return { values: [l1, l2], vectors: [vec(l1), vec(l2)] };
}

if (require.main === module) {
  const A = [[3, 1, 1], [-1, 3, 1]];
  const AAT = multiply(A, transpose(A));
  const { values } = eigen2x2(AAT);
  const sigma1 = Math.sqrt(values[0]);
  const sigma2 = Math.sqrt(values[1]);
  assert(Math.abs(sigma1 - Math.sqrt(12)) < 1e-9 && Math.abs(sigma2 - Math.sqrt(10)) < 1e-9);
  console.log(`[PASS] JS SVD Math Library | sigma1=${sigma1.toFixed(4)}, sigma2=${sigma2.toFixed(4)}`);
}

module.exports = { transpose, multiply, eigen2x2 };
