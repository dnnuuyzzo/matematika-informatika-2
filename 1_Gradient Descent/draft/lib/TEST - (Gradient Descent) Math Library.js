/**
 * Pengujian Otomatis Pustaka Matematika Gradient Descent (Node.js).
 *
 * Memverifikasi operasi vektor, aktivasi sigmoid dan turunannya, fungsi biaya
 * Binary Cross-Entropy & MSE, konvergensi Logistic Regression, pembaruan
 * Momentum dan Adam pada fungsi kuadratik 2D, serta optimisasi 1D.
 */

const assert = require("assert");
const gd = require("./LIBRARY - (Gradient Descent) Math Library.js");

/** Menjalankan seluruh skenario verifikasi pustaka JavaScript Gradient Descent. */
function runTests() {
  // 1. Verifikasi dot product dan aktivasi sigmoid + turunan
  assert.strictEqual(gd.dot([1, 2, 3], [4, 5, 6]), 32);
  assert(Math.abs(gd.sigmoid(0) - 0.5) < 1e-12);
  assert(Math.abs(gd.sigmoidDerivative(0) - 0.25) < 1e-12);

  // Verifikasi turunan sigmoid terhadap beda hingga pusat
  const h = 1e-6;
  const numDeriv = (gd.sigmoid(1.2 + h) - gd.sigmoid(1.2 - h)) / (2 * h);
  assert(Math.abs(gd.sigmoidDerivative(1.2) - numDeriv) < 1e-7);

  // 2. Verifikasi fungsi biaya BCE dan MSE
  const bce = gd.binaryCrossEntropy([1, 0], [0.9, 0.1]);
  assert(bce > 0 && bce < 0.2);
  assert(Math.abs(gd.meanSquaredError([2.0, 4.0], [3.0, 2.0]) - 2.5) < 1e-12);

  // 3. Verifikasi konvergensi Logistic Regression
  const X = [[1, 0], [2, 0], [0, 1], [0, 2]];
  const y = [1, 1, 0, 0];
  let weights = [0, 0];
  let bias = 0;
  let firstLoss = 0;
  let lastLoss = 0;

  for (let i = 0; i < 300; i += 1) {
    const step = gd.logisticGradientStep(X, y, weights, bias, 0.2);
    if (i === 0) firstLoss = step.loss;
    weights = step.weights;
    bias = step.bias;
    lastLoss = step.loss;
  }
  assert(lastLoss < firstLoss && lastLoss < 0.15, "Loss Logistic Regression tidak konvergen.");

  // 4. Verifikasi Momentum dan Adam pada lembah elips f(x, y) = x^2 + 10y^2
  const grad2D = ([x, yVal]) => [2 * x, 20 * yVal];
  let pMom = [4.0, 2.0];
  let vel = [0.0, 0.0];
  for (let i = 0; i < 120; i += 1) {
    const res = gd.momentumStep(pMom, grad2D(pMom), vel, 0.08, 0.9);
    pMom = res.params;
    vel = res.velocity;
  }
  assert(pMom[0] ** 2 + 10 * pMom[1] ** 2 < 1e-3, "Momentum gagal konvergen pada fungsi 2D.");

  let pAdam = [4.0, 2.0];
  let mVec = [0.0, 0.0];
  let vVec = [0.0, 0.0];
  for (let t = 1; t <= 250; t += 1) {
    const res = gd.adamStep(pAdam, grad2D(pAdam), mVec, vVec, t, 0.25);
    pAdam = res.params;
    mVec = res.mVec;
    vVec = res.vVec;
  }
  assert(pAdam[0] ** 2 + 10 * pAdam[1] ** 2 < 1e-3, "Adam gagal konvergen pada fungsi 2D.");

  // 5. Verifikasi optimisasi 1D f(x) = (x - 3)^2 + 2
  const res1D = gd.minimize1D((x) => (x - 3) ** 2 + 2, (x) => 2 * (x - 3), -1.0, 0.2, 80);
  assert(Math.abs(res1D.xOpt - 3.0) < 1e-6);

  // 6. Verifikasi validasi error
  assert.throws(() => gd.dot([1, 2], [1]), RangeError);
  assert.throws(() => gd.logisticGradientStep(X, y, weights, bias, -0.1), RangeError);

  console.log(
    `[PASS] JS Test Gradient Descent | Loss ${firstLoss.toFixed(4)} -> ${lastLoss.toFixed(4)} | 1D x*=${res1D.xOpt.toFixed(6)}`
  );
}

runTests();
