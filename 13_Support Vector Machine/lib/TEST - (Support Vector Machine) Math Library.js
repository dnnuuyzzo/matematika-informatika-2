const assert = require("assert");
const svm = require("./LIBRARY - (Support Vector Machine) Math Library.js");

assert(Math.abs(svm.rbfKernel([1, 2], [1, 2], 0.5) - 1.0) < 1e-12);
const X = [[2, 2], [3, 3], [-2, -2], [-3, -3]];
const y = [1, 1, -1, -1];
const model = svm.trainKernelSVM(X, y, { C: 1.0, gamma: 0.2, lr: 0.05, epochs: 300 });
assert.strictEqual(model.predict([2.5, 2.5]), 1);
assert.strictEqual(model.predict([-2.5, -2.5]), -1);
console.log(`[PASS] JS Test Support Vector Machine | Classification passed`);
