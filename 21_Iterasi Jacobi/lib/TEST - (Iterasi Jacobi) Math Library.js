const assert = require("assert");
const jac = require("./LIBRARY - (Iterasi Jacobi) Math Library.js");

const A = [[4, 1], [1, 3]];
assert(jac.periksaDominanDiagonal(A));
const res = jac.iterasiJacobi(A, [5, 5], 1e-8, 200);
assert(Math.abs(res.x[0] - 10 / 11) < 1e-6 && Math.abs(res.x[1] - 15 / 11) < 1e-6);
console.log(`[PASS] JS Test Iterasi Jacobi | iter=${res.iter}`);
