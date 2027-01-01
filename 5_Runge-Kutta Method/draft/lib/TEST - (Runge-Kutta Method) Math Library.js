const assert = require("assert");
const rk = require("./LIBRARY - (Runge-Kutta Method) Math Library.js");

const poly = (x) => -2 * x ** 3 + 12 * x ** 2 - 20 * x + 8.5;
const resRk3 = rk.solveODE(poly, 0, 1, 1, 0.5, rk.rk3Step);
const exactPoly = 1 - 0.5 + 4 - 10 + 8.5;
assert(Math.abs(resRk3.ys[resRk3.ys.length - 1] - exactPoly) < 1e-10);

const resRk4 = rk.solveODE((_x, y) => -y, 0, 1, 1, 0.1, rk.rk4Step);
assert(Math.abs(resRk4.ys[resRk4.ys.length - 1] - Math.exp(-1)) < 1e-6);
console.log(`[PASS] JS Test Runge-Kutta | RK3 Poly & RK4 Decay passed`);
