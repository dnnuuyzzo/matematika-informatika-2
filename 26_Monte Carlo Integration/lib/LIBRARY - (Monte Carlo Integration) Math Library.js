// Custom Monte Carlo Integration Math Library (Node.js)
const assert = require("assert");

function lcmGenerate(n, a, c, m, z0) {
  let z = z0;
  const seq = [];
  for (let i = 0; i < n; i++) {
    z = (a * z + c) % m;
    seq.push(z);
  }
  return seq;
}

function monteCarloIntegrate(fn, a, b, nSamples = 20000, seed = 42) {
  let state = seed;
  let sum = 0;
  for (let i = 0; i < nSamples; i++) {
    state = (1664525 * state + 1013904223) % 4294967296;
    const u = state / 4294967296;
    sum += fn(a + (b - a) * u);
  }
  return ((b - a) * sum) / nSamples;
}

if (require.main === module) {
  const seq = lcmGenerate(5, 25, 15, 96, 1);
  assert.deepStrictEqual(seq, [40, 55, 46, 13, 52]);
  const integral = monteCarloIntegrate((x) => x * x, 0, 1, 50000, 7);
  assert(Math.abs(integral - 1 / 3) < 0.01, "Integral estimate off");
  console.log(`[PASS] JS Monte Carlo Math Library | int_0^1 x^2 dx = ${integral.toFixed(5)} (exact 0.33333)`);
}

module.exports = { lcmGenerate, monteCarloIntegrate };
