"use strict";

function integrateIntervals(x, y) {
  if (x.length !== y.length || x.length < 2) {
    throw new Error("Panjang x dan y harus sama dan minimal 2 titik.");
  }
  const rincian = [];
  for (let i = 0; i < x.length - 1; i += 1) {
    rincian.push(0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]));
  }
  const total = rincian.reduce((a, b) => a + b, 0);
  return { total, rincian };
}

function integrateFunction(func, a, b, n) {
  if (n < 1) throw new Error("Jumlah pias minimal 1.");
  const h = (b - a) / n;
  let total = 0.5 * (func(a) + func(b));
  for (let i = 1; i < n; i += 1) total += func(a + i * h);
  return total * h;
}

if (require.main === module) {
  const res = integrateFunction((x) => x * x, 0, 2, 1000);
  const eksak = 8 / 3;
  if (Math.abs(res - eksak) > 1e-4) {
    throw new Error(`Galat terlalu besar: ${res}`);
  }
  const { total } = integrateIntervals([0, 4, 8, 12, 16, 20, 24], [0.8, 0.9, 1.0, 2.5, 0.6, 1.0, 0.8]);
  console.log(`[PASS] JS Integral Trapezoid Math Library | f(x)=x^2->${res.toFixed(5)}, harian=${total.toFixed(2)} kWh`);
}

module.exports = { integrateIntervals, integrateFunction };
