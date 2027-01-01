const assert = require("assert");
const svd = require("./LIBRARY - (Singular Value Decomposition) Math Library.js");

const A = [[3, 1, 1], [-1, 3, 1]];
const AT = svd.transpose(A);
assert.strictEqual(AT.length, 3);
const AAT = svd.multiply(A, AT);
const { values } = svd.eigen2x2(AAT);
assert(Math.abs(Math.sqrt(values[0]) - Math.sqrt(12)) < 1e-6);
assert(Math.abs(Math.sqrt(values[1]) - Math.sqrt(10)) < 1e-6);
console.log(`[PASS] JS Test SVD | s1=${Math.sqrt(values[0]).toFixed(4)}, s2=${Math.sqrt(values[1]).toFixed(4)}`);
