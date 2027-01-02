/**
 * Pengujian Unit untuk Library Matematis Mandiri Metode Runge-Kutta (JavaScript / Node.js).
 *
 * Memverifikasi ketepatan polinomial derajat 4 eksak, orde konvergensi empiris
 * p ~= 4.0 untuk RK4, akurasi lintasan proyektil ideal terhadap rumus analitik (< 1e-6),
 * pengaruh hambatan udara non-linear, dan validasi masukan tidak sah.
 */

"use strict";

const assert = require("assert");
const path = require("path");

const rk = require(path.join(__dirname, "LIBRARY - (Runge-Kutta Method) Math Library.js"));

/** Menjalankan seluruh kasus pengujian library RK4 JavaScript. */
function runTests() {
  // 1. Uji polinomial derajat 4 eksak: y' = 4x^3 - 3x^2 + 2x - 1, y(0) = 5
  const fPoly = (x) => 4 * x * x * x - 3 * x * x + 2 * x - 1;
  const exPoly = (x) => x ** 4 - x ** 3 + x ** 2 - x + 5;
  const resPoly = rk.solveOdeScalar(fPoly, 0, 5, 2, 0.5, "rk4");
  const polyErr = Math.max(...resPoly.xs.map((x, i) => Math.abs(resPoly.ys[i] - exPoly(x))));
  assert.ok(polyErr < 1e-12, `Galat polinomial derajat 4 terlalu besar: ${polyErr}`);

  // 2. Uji orde konvergensi empiris RK4 p ~= 4.0 pada y' = -1.5y
  const hs = [0.2, 0.1, 0.05, 0.025];
  const exactEnd = Math.exp(-3.0);
  const errs = hs.map((h) => {
    const r = rk.solveOdeScalar((_x, y) => -1.5 * y, 0, 1, 2, h, "rk4");
    return Math.abs(r.ys[r.ys.length - 1] - exactEnd);
  });
  const ord = rk.estimateConvergenceOrder(hs, errs);
  assert.ok(ord.meanOrder > 3.85 && ord.meanOrder < 4.15, `Orde RK4 meleset: ${ord.meanOrder}`);

  // 2b. Uji satu langkah RK4 proyektil v0=20 m/s, sudut 45 deg, dt=0.01 s
  const rad45 = (45.0 * Math.PI) / 180.0;
  const s0 = [0.0, 0.0, 20.0 * Math.cos(rad45), 20.0 * Math.sin(rad45)];
  const s1 = rk.rk4SystemStep((t, s) => rk.projectileOde(t, s, 9.8, 0.0), 0.0, s0, 0.01);
  assert.ok(Math.abs(s1[0] - s0[2] * 0.01) < 1e-12, `x1 meleset: ${s1[0]}`);
  assert.ok(Math.abs(s1[1] - (s0[3] * 0.01 - 0.5 * 9.8 * 0.0001)) < 1e-12, `y1 meleset: ${s1[1]}`);

  // 3. Uji proyektil ideal RK4 vs rumus analitik eksak (< 1e-6)
  let maxProjErr = 0.0;
  for (const v0 of [20, 30, 40]) {
    for (const angle of [30, 45, 60]) {
      const sim = rk.simulateProjectile(v0, angle, 0.01, 9.8, 0.0);
      const ex = rk.exactProjectileMetrics(v0, angle, 9.8);
      const errR = Math.abs(sim.rangeM - ex.rangeM);
      const errH = Math.abs(sim.maxHeightM - ex.maxHeightM);
      const errT = Math.abs(sim.flightTimeS - ex.flightTimeS);
      maxProjErr = Math.max(maxProjErr, errR, errH, errT);
      assert.ok(errR < 1e-6 && errH < 1e-6 && errT < 1e-6, `Proyektil ideal gagal pada v0=${v0}, angle=${angle}`);
    }
  }

  // 4. Uji hambatan udara non-linear memperpendek jarak & menurunkan tinggi maksimum
  const vac = rk.simulateProjectile(40, 45, 0.01, 9.8, 0.0);
  const drag = rk.simulateProjectile(40, 45, 0.01, 9.8, 0.015);
  assert.ok(drag.rangeM < vac.rangeM && drag.maxHeightM < vac.maxHeightM);

  // 5. Uji validasi masukan
  assert.throws(() => rk.solveOdeScalar((_x, y) => -y, 0, 1, 1, 0, "rk4"));
  assert.throws(() => rk.simulateProjectile(30, 95, 0.01, 9.8, 0.0));

  console.log(
    `[PASS] JavaScript Runge-Kutta Math Library | PolyErr=${polyErr.toExponential(2)} | ` +
      `RK4Order=${ord.meanOrder.toFixed(4)} | MaxProjErr=${maxProjErr.toExponential(2)}`
  );
}

runTests();
