/**
 * Pustaka Matematika Inti untuk Optimisasi Gradient Descent (Node.js / JavaScript).
 *
 * Menyediakan fungsi operasi vektor, fungsi aktivasi sigmoid beserta turunannya,
 * fungsi biaya Binary Cross-Entropy (+ L2) dan MSE, pembaruan Batch GD, Momentum,
 * Adam, serta solver optimisasi fungsi skalar 1D.
 *
 * RUMUS MATEMATIS UTAMA:
 * - Dot product          : a . b = sum(a_i * b_i)
 * - Sigmoid              : sigma(z) = 1 / (1 + exp(-z)), sigma'(z) = sigma(z) * (1 - sigma(z))
 * - Binary Cross-Entropy : J(w, b) = -(1/m) * sum[y_i ln(p_i) + (1-y_i) ln(1-p_i)] + (lambda/(2m)) ||w||_2^2
 * - MSE                  : J_MSE = (1/m) * sum[(y_hat_i - y_i)^2]
 * - Gradien Logistik     : nabla_w J = (1/m) * X^T (y_hat - y) + (lambda/m) * w
 *                          dJ/db     = (1/m) * sum(y_hat_i - y_i)
 * - Momentum             : v_t = beta * v_{t-1} + (1 - beta) * g_t
 * - Adam                 : m_hat_t = m_t / (1 - beta1^t), v_hat_t = v_t / (1 - beta2^t)
 */

const assert = require("assert");

/**
 * Menghitung hasil kali titik (dot product) antara dua vektor berdimensi sama.
 * RUMUS MATEMATIS: a . b = sum_{i=0}^{n-1} a_i * b_i
 * @param {number[]} a Vektor pertama.
 * @param {number[]} b Vektor kedua.
 * @returns {number} Nilai skalar hasil dot product.
 */
function dot(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) {
    throw new RangeError("Vektor a dan b harus berupa array dengan panjang yang sama.");
  }
  return a.reduce((acc, val, idx) => acc + val * b[idx], 0.0);
}

/**
 * Menghitung fungsi aktivasi sigmoid dengan batas aman agar eksponensial tidak overflow.
 * RUMUS MATEMATIS: sigma(z) = 1 / (1 + e^(-z))
 * @param {number} z Skor linear.
 * @returns {number} Probabilitas pada rentang (0, 1).
 */
function sigmoid(z) {
  const zClipped = Math.max(Math.min(z, 500.0), -500.0);
  return 1.0 / (1.0 + Math.exp(-zClipped));
}

/**
 * Menghitung turunan pertama fungsi sigmoid terhadap skor linear z.
 * RUMUS MATEMATIS: sigma'(z) = sigma(z) * (1 - sigma(z))
 * @param {number} z Skor linear.
 * @returns {number} Nilai turunan sigmoid pada z.
 */
function sigmoidDerivative(z) {
  const s = sigmoid(z);
  return s * (1.0 - s);
}

/**
 * Menghitung fungsi biaya Binary Cross-Entropy dengan penalti regularisasi L2 opsional.
 * RUMUS MATEMATIS:
 *   J(w, b) = -(1/m) * sum[y_i ln(p_i) + (1-y_i) ln(1-p_i)] + (lambda/(2m)) * ||w||_2^2
 * @param {number[]} yTrue Label biner aktual (0 atau 1).
 * @param {number[]} yPred Probabilitas prediksi (0..1).
 * @param {number} [lambdaL2=0.0] Koefisien regularisasi L2.
 * @param {number[]|null} [weights=null] Vektor bobot w untuk penalti L2.
 * @returns {number} Nilai fungsi biaya.
 */
function binaryCrossEntropy(yTrue, yPred, lambdaL2 = 0.0, weights = null) {
  if (yTrue.length === 0 || yTrue.length !== yPred.length) {
    throw new RangeError("yTrue dan yPred harus tidak kosong dan memiliki panjang sama.");
  }
  const eps = 1e-15;
  const m = yTrue.length;
  const total = yTrue.reduce((acc, yt, idx) => {
    const p = Math.max(Math.min(yPred[idx], 1.0 - eps), eps);
    return acc + yt * Math.log(p) + (1.0 - yt) * Math.log(1.0 - p);
  }, 0.0);
  let loss = -total / m;
  if (lambdaL2 > 0.0 && Array.isArray(weights)) {
    loss += (lambdaL2 / (2.0 * m)) * dot(weights, weights);
  }
  return loss;
}

/**
 * Menghitung Mean Squared Error (MSE) antara target aktual dan prediksi.
 * RUMUS MATEMATIS: J_MSE = (1/m) * sum[(y_hat_i - y_i)^2]
 * @param {number[]} yTrue Nilai target aktual.
 * @param {number[]} yPred Nilai prediksi model.
 * @returns {number} Nilai MSE.
 */
function meanSquaredError(yTrue, yPred) {
  if (yTrue.length === 0 || yTrue.length !== yPred.length) {
    throw new RangeError("yTrue dan yPred harus tidak kosong dan memiliki panjang sama.");
  }
  const sumSq = yTrue.reduce((acc, yt, idx) => acc + (yPred[idx] - yt) ** 2, 0.0);
  return sumSq / yTrue.length;
}

/**
 * Melakukan satu iterasi Batch Gradient Descent pada model Logistic Regression.
 * RUMUS MATEMATIS:
 *   nabla_w J = (1/m) * X^T (y_hat - y) + (lambda/m) * w
 *   dJ/db     = (1/m) * sum(y_hat_i - y_i)
 *   w_{t+1}   = w_t - alpha * nabla_w J,  b_{t+1} = b_t - alpha * dJ/db
 * @param {number[][]} X Matriks fitur berukuran m x n.
 * @param {number[]} y Label biner berukuran m.
 * @param {number[]} weights Vektor bobot saat ini berukuran n.
 * @param {number} bias Nilai bias saat ini.
 * @param {number} [lr=0.1] Laju pembelajaran (learning rate alpha > 0).
 * @param {number} [lambdaL2=0.0] Koefisien regularisasi L2.
 * @returns {{weights: number[], bias: number, loss: number, dW: number[], db: number}}
 */
function logisticGradientStep(X, y, weights, bias, lr = 0.1, lambdaL2 = 0.0) {
  if (lr <= 0.0) {
    throw new RangeError("Learning rate harus positif (> 0).");
  }
  const m = y.length;
  const n = X[0].length;
  const yPred = X.map((row) => sigmoid(dot(row, weights) + bias));
  const dW = new Array(n).fill(0.0);
  let db = 0.0;

  for (let i = 0; i < m; i += 1) {
    // Galat residu e_i = y_hat_i - y_i
    const err = yPred[i] - y[i];
    db += err;
    for (let j = 0; j < n; j += 1) {
      dW[j] += err * X[i][j];
    }
  }

  const gradW = dW.map((g, j) => g / m + (lambdaL2 / m) * weights[j]);
  const gradB = db / m;

  return {
    weights: weights.map((w, j) => w - lr * gradW[j]),
    bias: bias - lr * gradB,
    loss: binaryCrossEntropy(y, yPred, lambdaL2, weights),
    dW: gradW,
    db: gradB,
  };
}

/**
 * Melakukan satu langkah pembaruan Momentum untuk vektor parameter.
 * RUMUS MATEMATIS:
 *   v_t = beta * v_{t-1} + (1 - beta) * g_t
 *   x_{t+1} = x_t - alpha * v_t
 * @param {number[]} params Parameter saat ini.
 * @param {number[]} grad Vektor gradien saat ini.
 * @param {number[]} velocity Kecepatan sebelumnya v_{t-1}.
 * @param {number} [lr=0.1] Laju pembelajaran alpha.
 * @param {number} [beta=0.9] Koefisien momentum beta in [0, 1).
 * @returns {{params: number[], velocity: number[]}}
 */
function momentumStep(params, grad, velocity, lr = 0.1, beta = 0.9) {
  if (lr <= 0.0 || beta < 0.0 || beta >= 1.0) {
    throw new RangeError("Parameter lr harus > 0 dan beta berada di [0, 1).");
  }
  const newVelocity = velocity.map((v, j) => beta * v + (1.0 - beta) * grad[j]);
  const newParams = params.map((p, j) => p - lr * newVelocity[j]);
  return { params: newParams, velocity: newVelocity };
}

/**
 * Melakukan satu langkah pembaruan Adam (Adaptive Moment Estimation).
 * RUMUS MATEMATIS:
 *   m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
 *   v_t = beta2 * v_{t-1} + (1 - beta2) * (g_t^2)
 *   x_{t+1} = x_t - alpha * (m_t / (1 - beta1^t)) / (sqrt(v_t / (1 - beta2^t)) + eps)
 */
function adamStep(params, grad, mVec, vVec, t, lr = 0.01, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) {
  if (t < 1 || lr <= 0.0) {
    throw new RangeError("Iterasi t harus >= 1 dan lr > 0.");
  }
  const newM = mVec.map((mVal, j) => beta1 * mVal + (1.0 - beta1) * grad[j]);
  const newV = vVec.map((vVal, j) => beta2 * vVal + (1.0 - beta2) * grad[j] * grad[j]);
  const b1Corr = 1.0 - beta1 ** t;
  const b2Corr = 1.0 - beta2 ** t;
  const newParams = params.map(
    (p, j) => p - lr * (newM[j] / b1Corr) / (Math.sqrt(newV[j] / b2Corr) + eps)
  );
  return { params: newParams, mVec: newM, vVec: newV };
}

/**
 * Meminimalkan fungsi skalar 1D f(x) menggunakan Gradient Descent.
 * RUMUS MATEMATIS: x_{t+1} = x_t - alpha * f'(x_t)
 * @param {(x: number) => number} f Fungsi objektif skalar.
 * @param {(x: number) => number} df Turunan f'(x).
 * @param {number} x0 Titik awal.
 * @param {number} [lr=0.1] Laju pembelajaran alpha.
 * @param {number} [nIter=100] Jumlah iterasi maksimum.
 * @returns {{xOpt: number, fOpt: number, history: number[]}}
 */
function minimize1D(f, df, x0, lr = 0.1, nIter = 100) {
  if (lr <= 0.0 || nIter < 1) {
    throw new RangeError("lr harus > 0 dan nIter >= 1.");
  }
  let x = x0;
  const history = [x];
  for (let i = 0; i < nIter; i += 1) {
    x -= lr * df(x);
    history.push(x);
  }
  return { xOpt: x, fOpt: f(x), history };
}

// Pengujian mandiri saat berkas dijalankan langsung melalui Node.js
if (require.main === module) {
  const X = [[1, 0], [2, 0], [0, 1], [0, 2]];
  const y = [1, 1, 0, 0];
  let weights = [0, 0];
  let bias = 0;
  let initialLoss = 0;
  let finalLoss = 0;

  for (let step = 0; step < 300; step += 1) {
    const res = logisticGradientStep(X, y, weights, bias, 0.2);
    if (step === 0) initialLoss = res.loss;
    weights = res.weights;
    bias = res.bias;
    finalLoss = res.loss;
  }

  const min1D = minimize1D((x) => (x - 3) ** 2 + 2, (x) => 2 * (x - 3), -1.0, 0.2, 60);
  assert(finalLoss < initialLoss && finalLoss < 0.15, "Loss logistik harus konvergen");
  assert(Math.abs(min1D.xOpt - 3.0) < 1e-6, "minimize1D harus konvergen ke x* = 3");
  console.log(
    `[PASS] JS Gradient Descent Math Library | Loss ${initialLoss.toFixed(4)} -> ${finalLoss.toFixed(4)} | x*=${min1D.xOpt.toFixed(6)}`
  );
}

module.exports = {
  dot,
  sigmoid,
  sigmoidDerivative,
  binaryCrossEntropy,
  meanSquaredError,
  logisticGradientStep,
  momentumStep,
  adamStep,
  minimize1D,
};
