// Custom Conjugate Gradient Math Library (Node.js)
const assert = require("assert");

const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const matvec = (A, x) => A.map((row) => dot(row, x));

function linearCG(A, b, tol = 1e-10) {
  const n = b.length;
  let x = new Array(n).fill(0);
  let r = b.slice();
  let p = r.slice();
  let rsOld = dot(r, r);

  for (let k = 0; k < n * 2; k++) {
    if (Math.sqrt(rsOld) < tol) break;
    const Ap = matvec(A, p);
    const alpha = rsOld / dot(p, Ap);
    x = x.map((xi, i) => xi + alpha * p[i]);
    r = r.map((ri, i) => ri - alpha * Ap[i]);
    const rsNew = dot(r, r);
    if (Math.sqrt(rsNew) < tol) break;
    const beta = rsNew / rsOld;
    p = r.map((ri, i) => ri + beta * p[i]);
    rsOld = rsNew;
  }
  return x;
}

if (require.main === module) {
  const A = [[4, 1], [1, 3]];
  const b = [1, 2];
  const x = linearCG(A, b);
  const residual = Math.hypot(4 * x[0] + x[1] - 1, x[0] + 3 * x[1] - 2);
  assert(residual < 1e-9, "Linear CG residual too high");
  console.log(`[PASS] JS Conjugate Gradient Math Library | x=[${x.map((v) => v.toFixed(4)).join(", ")}], res=${residual.toExponential(2)}`);
}

module.exports = { linearCG };
