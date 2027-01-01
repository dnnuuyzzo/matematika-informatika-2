// Custom Algebraic Limit Math Library (Node.js)
const assert = require("assert");

function numericLimit(fn, c, tol = 1e-4) {
  let left = NaN;
  let right = NaN;
  for (let i = 0; i < 6; i++) {
    const h = 0.1 / 10 ** i;
    left = fn(c - h);
    right = fn(c + h);
  }
  if (!Number.isFinite(left) || !Number.isFinite(right)) return NaN;
  return Math.abs(left - right) < tol ? (left + right) / 2 : NaN;
}

function limitInfinity(fn) {
  return fn(1e6);
}

if (require.main === module) {
  const l1 = numericLimit((x) => (x * x - 4) / (x - 2), 2);
  const l2 = numericLimit((x) => Math.sin(x) / x, 0);
  const l3 = limitInfinity((x) => (3 * x * x + 5 * x - 2) / (2 * x * x - 7 * x + 3));
  assert(Math.abs(l1 - 4) < 1e-4);
  assert(Math.abs(l2 - 1) < 1e-4);
  assert(Math.abs(l3 - 1.5) < 1e-4);
  console.log(`[PASS] JS Limit Math Library | (x^2-4)/(x-2)->${l1.toFixed(4)}, sin(x)/x->${l2.toFixed(4)}, inf->${l3.toFixed(4)}`);
}

module.exports = { numericLimit, limitInfinity };
