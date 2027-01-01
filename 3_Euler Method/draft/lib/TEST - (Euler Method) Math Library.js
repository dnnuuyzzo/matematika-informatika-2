/**
 * Pengujian Otomatis Pustaka Matematika Metode Euler (Node.js).
 *
 * Memverifikasi akurasi solusi analitik, orde konvergensi empiris O(h),
 * kestabilan A-stable Backward Euler pada persamaan stiff, solver sistem 2D,
 * metrik galat, serta validasi error input.
 */

const assert = require("assert");
const euler = require("./LIBRARY - (Euler Method) Math Library.js");

/** Menjalankan seluruh skenario verifikasi pustaka JavaScript Metode Euler. */
function runTests() {
  const fExp = (_x, y) => -y;
  const exact = Math.exp(-1);

  // 1. Akurasi Explicit, Backward, dan Modified Euler
  const resExp = euler.solveEuler(fExp, 0, 1, 1, 0.01, "explicit");
  const resBck = euler.solveEuler(fExp, 0, 1, 1, 0.01, "backward");
  const resMod = euler.solveEuler(fExp, 0, 1, 1, 0.01, "modified");
  assert(Math.abs(resExp.ys[resExp.ys.length - 1] - exact) < 5e-3);
  assert(Math.abs(resBck.ys[resBck.ys.length - 1] - exact) < 5e-3);
  assert(Math.abs(resMod.ys[resMod.ys.length - 1] - exact) < 1e-4);

  // 2. Orde konvergensi empiris p ≈ 1.0 (Explicit & Backward)
  const hs = [0.2, 0.1, 0.05, 0.025];
  const errsExp = hs.map((h) => {
    const r = euler.solveEuler(fExp, 0, 1, 1, h, "explicit");
    return Math.abs(r.ys[r.ys.length - 1] - exact);
  });
  const errsBck = hs.map((h) => {
    const r = euler.solveEuler(fExp, 0, 1, 1, h, "backward");
    return Math.abs(r.ys[r.ys.length - 1] - exact);
  });
  const orderExp = euler.estimateConvergenceOrder(hs, errsExp);
  const orderBck = euler.estimateConvergenceOrder(hs, errsBck);
  assert(orderExp > 0.88 && orderExp < 1.12, `Orde Explicit tidak sesuai: ${orderExp}`);
  assert(orderBck > 0.88 && orderBck < 1.12, `Orde Backward tidak sesuai: ${orderBck}`);

  // 3. Stabilitas Backward Euler pada persamaan stiff dy/dx = -20y dengan h = 0.2
  const stiffBck = euler.solveEuler((_x, y) => -20 * y, 0, 1, 2, 0.2, "backward");
  const stiffExp = euler.solveEuler((_x, y) => -20 * y, 0, 1, 2, 0.2, "explicit");
  assert(Math.abs(stiffExp.ys[stiffExp.ys.length - 1]) > 100.0);
  assert(stiffBck.ys[stiffBck.ys.length - 1] >= 0.0 && stiffBck.ys[stiffBck.ys.length - 1] < 1e-4);

  // 4. Sistem PDB 2D osilator harmonik: q' = p, p' = -q
  const osc = euler.solveSystemEuler((_t, s) => [s[1], -s[0]], 0, [1, 0], Math.PI, 0.01, true);
  assert(Math.abs(osc.ys[osc.ys.length - 1][0] - -1.0) < 1e-2);

  // 5. Validasi error input
  assert.throws(() => euler.solveEuler(fExp, 0, 1, 1, 0), RangeError);
  assert.throws(() => euler.solveEuler(fExp, 2, 1, 1, 0.1), RangeError);

  console.log(
    `[PASS] JS Test Euler Method | pExp=${orderExp.toFixed(2)}, pBck=${orderBck.toFixed(2)}, StiffBck=${stiffBck.ys[stiffBck.ys.length - 1].toExponential(2)}`
  );
}

runTests();
