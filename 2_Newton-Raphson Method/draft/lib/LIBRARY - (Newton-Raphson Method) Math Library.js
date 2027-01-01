// Custom Newton-Raphson Math Library (Node.js)
const assert = require("assert");

function numericDerivative1D(fn, x, h = 1e-5) {
  const fp = fn(x + h);
  const fm = fn(x);
  const fnm = fn(x - h);
  return {
    grad: (fp - fnm) / (2 * h),
    hess: (fp - 2 * fm + fnm) / (h * h),
  };
}

function newtonRaphsonRoot(fn, dfn, x0, maxIter = 50, tol = 1e-10) {
  let x = x0;
  for (let i = 0; i < maxIter; i++) {
    const fx = fn(x);
    const dfx = dfn ? dfn(x) : numericDerivative1D(fn, x).grad;
    if (Math.abs(dfx) < 1e-12) break;
    const xNew = x - fx / dfx;
    const converged = Math.abs(xNew - x) < tol;
    x = xNew;
    if (converged) break;
  }
  return x;
}

if (require.main === module) {
  const sqrt2 = newtonRaphsonRoot((x) => x * x - 2, (x) => 2 * x, 1.5);
  assert(Math.abs(sqrt2 - Math.SQRT2) < 1e-9, "Root of x^2 - 2 failed");

  const cubicRoot = newtonRaphsonRoot((x) => x ** 3 - 5 * x + 1, null, 2.0);
  assert(Math.abs(cubicRoot ** 3 - 5 * cubicRoot + 1) < 1e-8, "Cubic root failed");

  console.log(`[PASS] JS Newton-Raphson Math Library | sqrt(2)=${sqrt2.toFixed(8)}, cubicRoot=${cubicRoot.toFixed(6)}`);
}

module.exports = { numericDerivative1D, newtonRaphsonRoot };
