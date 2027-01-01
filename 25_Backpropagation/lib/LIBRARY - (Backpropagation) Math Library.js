"use strict";

function sigmoid(z) {
  return 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, z))));
}

function sigmoidDerivative(s) {
  return s * (1 - s);
}

function trainXorBpnn(epochs = 4000, lr = 0.5) {
  const X = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const Y = [0, 1, 1, 0];
  let W1 = [[0.4, -0.5], [0.3, 0.6]];
  let b1 = [0.1, -0.1];
  let W2 = [0.5, -0.4];
  let b2 = 0.0;

  let finalLoss = 0;
  for (let ep = 0; ep < epochs; ep += 1) {
    finalLoss = 0;
    for (let i = 0; i < X.length; i += 1) {
      const [x0, x1] = X[i];
      const h0 = sigmoid(x0 * W1[0][0] + x1 * W1[1][0] + b1[0]);
      const h1 = sigmoid(x0 * W1[0][1] + x1 * W1[1][1] + b1[1]);
      const out = sigmoid(h0 * W2[0] + h1 * W2[1] + b2);

      const err = out - Y[i];
      finalLoss += err * err;
      const dOut = err * sigmoidDerivative(out);

      const dh0 = dOut * W2[0] * sigmoidDerivative(h0);
      const dh1 = dOut * W2[1] * sigmoidDerivative(h1);

      W2[0] -= lr * dOut * h0;
      W2[1] -= lr * dOut * h1;
      b2 -= lr * dOut;

      W1[0][0] -= lr * dh0 * x0;
      W1[1][0] -= lr * dh0 * x1;
      b1[0] -= lr * dh0;

      W1[0][1] -= lr * dh1 * x0;
      W1[1][1] -= lr * dh1 * x1;
      b1[1] -= lr * dh1;
    }
    finalLoss /= X.length;
  }
  return { finalLoss };
}

if (require.main === module) {
  const { finalLoss } = trainXorBpnn(5000, 0.6);
  if (finalLoss > 0.01) {
    throw new Error(`XOR BPNN tidak konvergen: loss=${finalLoss}`);
  }
  console.log(`[PASS] JS Backpropagation Math Library | XOR MSE=${finalLoss.toFixed(6)}`);
}

module.exports = { sigmoid, sigmoidDerivative, trainXorBpnn };
