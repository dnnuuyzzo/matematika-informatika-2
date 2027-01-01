const assert = require("assert");
const tr = require("./LIBRARY - (Integral Numerik Metode Trapezoid) Math Library.js");

const area = tr.integrateFunction((x) => x * x, 0, 2, 200);
assert(Math.abs(area - 8 / 3) < 1e-4);
const res = tr.integrateIntervals([0, 4, 8, 12, 16, 20, 24], [0.8, 0.9, 1.0, 2.5, 0.6, 1.0, 0.8]);
assert(Math.abs(res.total - 27.2) < 1e-9);
console.log(`[PASS] JS Test Integral Trapezoid | harian=${res.total.toFixed(2)} kWh`);
