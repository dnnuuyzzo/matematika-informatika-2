const assert = require("assert");
const nr = require("./LIBRARY - (Newton-Raphson Method) Math Library.js");

const { grad, hess } = nr.numericDerivative1D((x) => x ** 3, 2.0);
assert(Math.abs(grad - 12.0) < 1e-4);
assert(Math.abs(hess - 12.0) < 1e-3);

const root = nr.newtonRaphsonRoot((x) => x * x - 2, (x) => 2 * x, 1.5);
assert(Math.abs(root - Math.SQRT2) < 1e-10);
console.log(`[PASS] JS Test Newton-Raphson | sqrt(2)=${root.toFixed(8)}`);
