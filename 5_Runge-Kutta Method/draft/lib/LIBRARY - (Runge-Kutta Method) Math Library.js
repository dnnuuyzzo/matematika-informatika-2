// Custom Runge-Kutta Math Library (Node.js)
const assert = require("assert");

function rk3Step(f, x, y, h) {
  const k1 = h * f(x, y);
  const k2 = h * f(x + 0.5 * h, y + 0.5 * k1);
  const k3 = h * f(x + h, y - k1 + 2 * k2);
  return y + (k1 + 4 * k2 + k3) / 6;
}

function rk4Step(f, x, y, h) {
  const k1 = f(x, y);
  const k2 = f(x + 0.5 * h, y + 0.5 * h * k1);
  const k3 = f(x + 0.5 * h, y + 0.5 * h * k2);
  const k4 = f(x + h, y + h * k3);
  return y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
}

function solveODE(f, x0, y0, xEnd, h, stepFn) {
  const nSteps = Math.max(1, Math.ceil((xEnd - x0) / h - 1e-12));
  let x = x0;
  let y = y0;
  const xs = [x];
  const ys = [y];
  for (let i = 0; i < nSteps; i++) {
    const hCurr = Math.min(h, xEnd - x);
    y = stepFn(f, x, y, hCurr);
    x += hCurr;
    xs.push(x);
    ys.push(y);
  }
  return { xs, ys };
}

if (require.main === module) {
  const fPoly = (x, _y) => -2 * x ** 3 + 12 * x ** 2 - 20 * x + 8.5;
  const exactPoly = (x) => -0.5 * x ** 4 + 4 * x ** 3 - 10 * x ** 2 + 8.5 * x + 1;
  const res3 = solveODE(fPoly, 0, 1, 1, 0.5, rk3Step);
  const err3 = Math.abs(res3.ys[res3.ys.length - 1] - exactPoly(1));
  assert(err3 < 1e-12, "RK3 must be exact for cubic polynomial ODE");

  const res4 = solveODE((_x, y) => -1.5 * y, 0, 1, 2, 0.1, rk4Step);
  const err4 = Math.abs(res4.ys[res4.ys.length - 1] - Math.exp(-3));
  assert(err4 < 1e-6, "RK4 accuracy check failed");
  console.log(`[PASS] JS Runge-Kutta Math Library | RK3 Poly Err=${err3.toExponential(2)}, RK4 Decay Err=${err4.toExponential(2)}`);
}

module.exports = { rk3Step, rk4Step, solveODE };
