"use strict";

function powerIteration(matriks, maxIter = 1000, tol = 1e-9) {
  const n = matriks.length;
  let b = new Array(n).fill(1 / Math.sqrt(n));
  let lambdaPrev = 0;

  for (let iter = 0; iter < maxIter; iter += 1) {
    const bNew = matriks.map((row) => row.reduce((acc, v, j) => acc + v * b[j], 0));
    const norm = Math.sqrt(bNew.reduce((acc, v) => acc + v * v, 0));
    const bNext = bNew.map((v) => v / norm);
    const ab = matriks.map((row) => row.reduce((acc, v, j) => acc + v * bNext[j], 0));
    const lambdaCurr = bNext.reduce((acc, v, i) => acc + v * ab[i], 0);
    b = bNext;
    if (Math.abs(lambdaCurr - lambdaPrev) < tol) {
      lambdaPrev = lambdaCurr;
      break;
    }
    lambdaPrev = lambdaCurr;
  }
  return { eigenvalue: lambdaPrev, eigenvector: b };
}

if (require.main === module) {
  const { eigenvalue } = powerIteration([[2, 1], [1, 2]]);
  if (Math.abs(eigenvalue - 3.0) > 1e-6) {
    throw new Error(`Eigenvalue tidak akurat: ${eigenvalue}`);
  }
  console.log(`[PASS] JS Eigenvalue & Eigenvector Math Library | lambda_max=${eigenvalue.toFixed(6)}`);
}

module.exports = { powerIteration };
