const assert = require("assert");
const gs = require("./LIBRARY - (Gauss-Seidel) Math Library.js");

const A = [[4, -1, 1], [-1, 3, -1], [1, -1, 2]];
const b = [10, 15, 10];
const res = gs.iterasiGaussSeidel(A, b, 1e-7, 100);
assert(Math.abs(res.x[0] - 45 / 17) < 1e-5);
console.log(`[PASS] JS Test Gauss-Seidel | iter=${res.iter}`);
