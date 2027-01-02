/**
 * Pengujian Unit untuk Library Matematis Mandiri Metode Heun (JavaScript / Node.js).
 *
 * Memverifikasi ketepatan polinomial kuadratik, orde konvergensi global O(h^2),
 * keakuratan sistem osilator harmonik teredam untuk tiga rezim redaman,
 * konvergensi metode Heun iteratif, dan validasi masukan h <= 0.
 */

"use strict";

const assert = require("assert");
const path = require("path");

const heun = require(path.join(__dirname, "LIBRARY - (Heun Method) Math Library.js"));

/** Menjalankan seluruh kasus pengujian library Heun JS. */
function runTests() {
  // 1. Uji eksak pada polinomial kuadratik: y' = 2t + 3, y(0) = 1 -> y(t) = t^2 + 3t + 1
  const polyRes = heun.solveOdeHeun((t) => 2 * t + 3, 0, 1, 4, 0.5);
  const maxPolyErr = Math.max(
    ...polyRes.ts.map((t, i) => Math.abs(polyRes.ys[i] - (t * t + 3 * t + 1)))
  );
  assert.ok(maxPolyErr < 1e-12, `Galat kuadratik terlalu besar: ${maxPolyErr}`);

  // 2. Uji orde konvergensi empiris p ~= 2.0 pada y' = -1.5y
  const hs = [0.2, 0.1, 0.05, 0.025, 0.0125];
  const exactEnd = Math.exp(-3.0);
  const errsHeun = hs.map((h) => {
    const r = heun.solveOdeHeun((_t, y) => -1.5 * y, 0, 1, 2, h);
    return Math.abs(r.ys[r.ys.length - 1] - exactEnd);
  });
  const order = heun.estimateConvergenceOrder(hs, errsHeun);
  assert.ok(
    order.meanOrder > 1.95 && order.meanOrder < 2.15,
    `Orde konvergensi Heun di luar rentang: ${order.meanOrder}`
  );

  // 3. Uji ketiga rezim redaman osilator harmonik teredam vs eksak (m = 5 kg)
  const m = 5.0;
  const k = 26.8;
  const regimes = [
    ["underdamped", 0.9],
    ["critically_damped", 2.0 * Math.sqrt(m * k)],
    ["overdamped", 35.0],
  ];
  let worstRegimeErr = 0.0;
  for (const [expected, b] of regimes) {
    const info = heun.classifyDampingRegime(m, k, b);
    assert.strictEqual(info.regime, expected);
    const sim = heun.solveSystemHeun(
      (t, s) => heun.dampedOscillatorOde(t, s, m, k, b),
      0,
      [0.8, 2.0],
      3.0,
      0.005
    );
    const maxErr = Math.max(
      ...sim.ts.map((t, i) => {
        const ex = heun.exactDampedOscillator(t, 0.8, 2.0, m, k, b);
        return Math.abs(sim.ys[i][0] - ex.x);
      })
    );
    worstRegimeErr = Math.max(worstRegimeErr, maxErr);
    assert.ok(maxErr < 1e-3, `Galat rezim ${expected} terlalu besar: ${maxErr}`);
  }

  // 3b. Verifikasi satu langkah manual (x0 = 0.56, v0 = 10, h = 0.1)
  const step1 = heun.heunSystemStep(
    (t, s) => heun.dampedOscillatorOde(t, s, 5.0, 26.8, 0.9),
    0.0,
    [0.56, 10.0],
    0.1
  );
  assert.ok(Math.abs(step1[0] - 1.535992) < 1e-9, `x1 tidak cocok: ${step1[0]}`);
  assert.ok(Math.abs(step1[1] - 9.25616144) < 1e-9, `v1 tidak cocok: ${step1[1]}`);

  // 4. Uji Heun iteratif lebih akurat dari Heun 1-korektor pada h = 0.1
  const stdRes = heun.solveOdeHeun((_t, y) => -2.0 * y, 0, 1, 2, 0.1);
  const iterRes = heun.solveOdeHeunIterative((_t, y) => -2.0 * y, 0, 1, 2, 0.1, 1e-12);
  const exact2 = Math.exp(-4.0);
  assert.ok(
    Math.abs(iterRes.ys[iterRes.ys.length - 1] - exact2) <
      Math.abs(stdRes.ys[stdRes.ys.length - 1] - exact2)
  );

  // 5. Uji error handling h <= 0
  assert.throws(() => heun.solveOdeHeun((_t, y) => -y, 0, 1, 1, 0), /positif/);
  assert.throws(() => heun.solveOdeHeun((_t, y) => -y, 0, 1, 1, -0.1), /positif/);

  console.log(
    `[PASS] JavaScript Heun Math Library | PolyErr=${maxPolyErr.toExponential(2)} | ` +
      `Order=${order.meanOrder.toFixed(4)} | MaxRegimeErr=${worstRegimeErr.toExponential(2)}`
  );
}

runTests();
