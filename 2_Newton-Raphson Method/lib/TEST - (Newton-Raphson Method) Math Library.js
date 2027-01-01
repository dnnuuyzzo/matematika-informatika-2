/**
 * TEST - (Newton-Raphson Method) Math Library.js
 * Pengujian otomatis pustaka Newton-Raphson & analisis suku bunga kredit (Node.js).
 */

const assert = require("assert");
const nr = require("./LIBRARY - (Newton-Raphson Method) Math Library.js");

const sqrt2 = nr.newtonRaphsonRoot((x) => x * x - 2, (x) => 2 * x, 1.5, 1e-12);
assert(Math.abs(sqrt2.root - Math.SQRT2) < 1e-11, "Akar kuadrat 2 tidak tepat");

const pv = 17930000;
const r12 = nr.solveCreditInterest(pv, 2007000, 12, 0.049895, 1e-6);
const r24 = nr.solveCreditInterest(pv, 1411000, 24, 0.05663, 1e-6);
const r36 = nr.solveCreditInterest(pv, 930000, 36, 0.03699, 1e-6);

assert(Math.abs(r12.bungaBulanan - 0.048598) < 1e-4, "Bunga 12 bulan tidak sesuai");
assert(Math.abs(r24.bungaBulanan - 0.05865) < 1e-4, "Bunga 24 bulan tidak sesuai");
assert(Math.abs(r36.bungaBulanan - 0.0386) < 1e-4, "Bunga 36 bulan tidak sesuai");

console.log(
  `[PASS] JS Test Newton-Raphson Kredit | j12=${(r12.bungaBulanan * 100).toFixed(4)}% | j24=${(r24.bungaBulanan * 100).toFixed(4)}% | j36=${(r36.bungaBulanan * 100).toFixed(4)}%`
);
