const assert = require("assert");
const lim = require("./LIBRARY - (Limit Fungsi Aljabar) Math Library.js");

const v1 = lim.numericLimit((x) => (x * x - 4) / (x - 2), 2.0);
const v2 = lim.numericLimit((x) => Math.sin(x) / x, 0.0);
const vInf = lim.limitInfinity((x) => (3 * x * x + 5 * x - 2) / (2 * x * x - 7 * x + 3));
assert(Math.abs(v1 - 4.0) < 1e-4 && Math.abs(v2 - 1.0) < 1e-4 && Math.abs(vInf - 1.5) < 1e-4);
console.log(`[PASS] JS Test Limit Fungsi Aljabar | v1=${v1.toFixed(4)}, v2=${v2.toFixed(4)}, inf=${vInf.toFixed(4)}`);
