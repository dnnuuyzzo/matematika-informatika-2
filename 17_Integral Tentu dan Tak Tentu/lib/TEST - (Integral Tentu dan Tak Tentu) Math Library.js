const assert = require("assert");
const it = require("./LIBRARY - (Integral Tentu dan Tak Tentu) Math Library.js");

assert(Math.abs(it.integralTentuPolinomial([1, -2, 3], 0, 3) - 21.0) < 1e-9);
assert(Math.abs(it.volumeCakram((x) => x * x, 0, 2, 1000) - (32 / 5) * Math.PI) < 1e-5);
console.log(`[PASS] JS Test Integral Tentu dan Tak Tentu | poly & disk volume passed`);
