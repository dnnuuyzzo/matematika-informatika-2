const assert = require("assert");
const pca = require("./LIBRARY - (Principal Component Analysis) Math Library.js");

const X = [[1, 2], [2, 4], [3, 6], [4, 8]];
const cov = pca.covarianceMatrix(X);
const { eigenvalue, eigenvector } = pca.powerIteration(cov);
assert(Math.abs(eigenvalue - 25 / 3) < 1e-4);
assert(Math.abs(Math.abs(eigenvector[1] / eigenvector[0]) - 2.0) < 1e-4);
console.log(`[PASS] JS Test PCA | Top eigenvalue=${eigenvalue.toFixed(4)}`);
