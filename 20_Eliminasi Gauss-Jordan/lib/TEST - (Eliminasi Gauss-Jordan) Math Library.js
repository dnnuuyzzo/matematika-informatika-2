const assert = require("assert");
const gj = require("./LIBRARY - (Eliminasi Gauss-Jordan) Math Library.js");

const A = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]];
const b = [8, -11, -3];
const x = gj.selesaikanSpl(A, b);
assert(Math.abs(x[0] - 2) < 1e-9 && Math.abs(x[1] - 3) < 1e-9 && Math.abs(x[2] + 1) < 1e-9);
console.log(`[PASS] JS Test Eliminasi Gauss-Jordan | x=[${x.map((v) => v.toFixed(2)).join(", ")}]`);
