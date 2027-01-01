"use strict";

function buildGoogleMatrix(adj, damping = 0.85) {
  const n = adj.length;
  return adj.map((row) => {
    const rowSum = row.reduce((a, b) => a + b, 0);
    return row.map((v) => {
      const s = rowSum > 0 ? v / rowSum : 1 / n;
      return damping * s + (1 - damping) / n;
    });
  });
}

function powerIteration(G, maxIter = 100, tol = 1e-8) {
  const n = G.length;
  let scores = new Array(n).fill(1 / n);
  let iter = 0;
  for (let k = 1; k <= maxIter; k += 1) {
    iter = k;
    const next = new Array(n).fill(0);
    for (let j = 0; j < n; j += 1) {
      for (let i = 0; i < n; i += 1) next[j] += scores[i] * G[i][j];
    }
    const diff = next.reduce((acc, v, idx) => acc + Math.abs(v - scores[idx]), 0);
    scores = next;
    if (diff < tol) break;
  }
  return { scores, iter };
}

if (require.main === module) {
  const A = [[0, 1, 0], [1, 0, 1], [1, 0, 0]];
  const G = buildGoogleMatrix(A, 0.85);
  const { scores, iter } = powerIteration(G, 100, 1e-8);
  const sum = scores.reduce((a, b) => a + b, 0);
  if (Math.abs(sum - 1.0) > 1e-7) throw new Error(`Total PageRank != 1: ${sum}`);
  console.log(`[PASS] JS PageRank Math Library | scores=[${scores.map((v) => v.toFixed(4)).join(", ")}], iter=${iter}`);
}

module.exports = { buildGoogleMatrix, powerIteration };
