const assert = require("assert");
const eg = require("./LIBRARY - (Eliminasi Gauss) Math Library.js");

const A = [[1, 1, 1], [2, 3, 1], [1, 2, 3]];
const b = [6, 14, 14];
const x = eg.selesaikanSpl(A, b);
assert(eg.cekResidu(A, b, x) < 1e-10);
assert(Math.abs(x[0]) < 1e-9 && Math.abs(x[1] - 4) < 1e-9 && Math.abs(x[2] - 2) < 1e-9);
console.log(`[PASS] JS Test Eliminasi Gauss | x=[${x.map((v) => v.toFixed(2)).join(", ")}]`);
