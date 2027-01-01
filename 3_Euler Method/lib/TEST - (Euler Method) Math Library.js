/**
 * TEST - (Euler Method) Math Library.js
 * Pengujian otomatis pustaka Metode Euler dan Simulasi Gerak Pegas (Node.js).
 */

const assert = require("assert");
const euler = require("./LIBRARY - (Euler Method) Math Library.js");

const res001 = euler.solveSpringEuler(10.0, 0.1, 0.2, 0.0, 2 * Math.PI, 0.001);
const exact001 = euler.springExactX(res001.t, 10.0, 0.1, 0.2);
const rmse001 = euler.computeRmse(exact001, res001.x);
assert(rmse001 < 0.035, "RMSE Euler pegas pada h=0.001 harus berada dalam batas orde O(h)");

const resSym = euler.solveSpringSymplectic(10.0, 0.1, 0.2, 0.0, 2 * Math.PI, 0.01);
const e0 = 0.5 * 10.0 * 0.2 * 0.2;
const nLast = resSym.x.length - 1;
const eLast = 0.5 * 0.1 * resSym.v[nLast] ** 2 + 0.5 * 10.0 * resSym.x[nLast] ** 2;
assert(Math.abs(eLast - e0) / e0 < 0.05, "Energi Symplectic Euler harus stabil");

const expRes = euler.solveOdeEuler((t, p) => 0.2 * p, 0.0, 100.0, 5.0, 0.01);
const expExact = 100.0 * Math.exp(1.0);
assert(Math.abs(expRes.y[expRes.y.length - 1] - expExact) / expExact < 0.01, "PDB eksponensial harus akurat");

console.log(
  `[PASS] JS Test Euler Gerak Pegas | RMSE(h=0.001)=${rmse001.toExponential(3)} | Symplectic Energy Drift=${(Math.abs(eLast - e0) / e0 * 100).toFixed(2)}%`
);
