const assert = require("assert");
const mc = require("./LIBRARY - (Monte Carlo Integration) Math Library.js");

const seq = mc.lcmGenerate(5, 25, 15, 96, 1);
assert.deepStrictEqual(seq, [40, 55, 46, 13, 52]);
const est = mc.monteCarloIntegrate((x) => x * x, 0, 1, 30000, 42);
assert(Math.abs(est - 1 / 3) < 0.01);
console.log(`[PASS] JS Test Monte Carlo | int_0^1 x^2 dx = ${est.toFixed(5)}`);
