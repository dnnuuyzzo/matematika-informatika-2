const assert = require("assert");
const bp = require("./LIBRARY - (Backpropagation) Math Library.js");

assert(Math.abs(bp.sigmoid(0) - 0.5) < 1e-12);
const res = bp.trainXorBpnn(5000, 0.6);
assert(res.finalLoss < 0.01);
console.log(`[PASS] JS Test Backpropagation | XOR MSE=${res.finalLoss.toFixed(6)}`);
