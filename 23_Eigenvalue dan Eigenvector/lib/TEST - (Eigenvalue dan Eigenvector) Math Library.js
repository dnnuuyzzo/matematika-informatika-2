const assert = require("assert");
const eig = require("./LIBRARY - (Eigenvalue dan Eigenvector) Math Library.js");

const res = eig.powerIteration([[2, 1], [1, 2]], 200, 1e-10);
assert(Math.abs(res.eigenvalue - 3.0) < 1e-6);
console.log(`[PASS] JS Test Eigenvalue & Eigenvector | lambda_max=${res.eigenvalue.toFixed(6)}`);
