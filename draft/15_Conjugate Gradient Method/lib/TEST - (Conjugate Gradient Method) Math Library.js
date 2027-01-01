const assert = require("assert");
const { linearCG } = require("./LIBRARY - (Conjugate Gradient Method) Math Library.js");

const A = [[4, 1], [1, 3]];
const b = [1, 2];
const x = linearCG(A, b);
const residual = Math.hypot(4 * x[0] + x[1] - 1, x[0] + 3 * x[1] - 2);
assert(residual < 1e-9);
assert(Math.abs(x[0] - 1 / 11) < 1e-8 && Math.abs(x[1] - 7 / 11) < 1e-8);
console.log(`[PASS] JS Test Conjugate Gradient | x=[${x.map((v) => v.toFixed(4)).join(", ")}]`);
