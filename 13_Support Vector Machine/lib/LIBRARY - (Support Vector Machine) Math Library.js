// Custom Support Vector Machine Math Library (Node.js)
const assert = require("assert");

const rbfKernel = (a, b, gamma = 0.5) => {
  const sq = a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0);
  return Math.exp(-gamma * sq);
};

function trainKernelSVM(X, y, { C = 1.0, gamma = 0.5, lr = 0.05, epochs = 200 } = {}) {
  const n = X.length;
  const alpha = new Array(n).fill(0);
  let b = 0;
  const reg = 1 / (C * n);

  const K = X.map((xi) => X.map((xj) => rbfKernel(xi, xj, gamma)));
  for (let ep = 0; ep < epochs; ep++) {
    const scores = K.map((row) => row.reduce((s, kij, j) => s + kij * alpha[j], 0) + b);
    for (let i = 0; i < n; i++) {
      const violated = y[i] * scores[i] < 1 ? 1 : 0;
      const gradB = -violated * y[i] / n;
      let gradA = 0;
      for (let j = 0; j < n; j++) {
        const vj = y[j] * scores[j] < 1 ? 1 : 0;
        gradA += -K[j][i] * vj * y[j] / n + reg * K[i][j] * alpha[j];
      }
      alpha[i] -= lr * gradA;
      b -= lr * gradB;
    }
  }
  return {
    predict: (pt) => (X.reduce((s, xi, j) => s + rbfKernel(pt, xi, gamma) * alpha[j], 0) + b >= 0 ? 1 : -1),
  };
}

if (require.main === module) {
  const X = [[-2, -2], [-1.5, -1], [2, 2], [1.5, 2.5]];
  const y = [1, 1, -1, -1];
  const svm = trainKernelSVM(X, y, { epochs: 150 });
  assert.strictEqual(svm.predict([-1.8, -1.5]), 1);
  assert.strictEqual(svm.predict([1.8, 2.2]), -1);
  console.log("[PASS] JS Support Vector Machine Math Library | Predictions match linearly separable test points");
}

module.exports = { rbfKernel, trainKernelSVM };
