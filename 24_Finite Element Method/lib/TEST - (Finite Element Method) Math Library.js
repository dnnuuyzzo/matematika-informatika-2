const assert = require("assert");
const fem = require("./LIBRARY - (Finite Element Method) Math Library.js");

assert(Math.abs(fem.triangleArea([0, 0], [1, 0], [0, 1]) - 0.5) < 1e-12);
const x = fem.solveLinearGauss([[4, 1], [1, 3]], [5, 5]);
assert(Math.abs(x[0] - 10 / 11) < 1e-9 && Math.abs(x[1] - 15 / 11) < 1e-9);
console.log(`[PASS] JS Test Finite Element Method | area=0.5`);
