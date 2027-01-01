// Custom Genetic Algorithm Math Library (Node.js)
const assert = require("assert");

function pathWeight(path, matrix, limit = 9999) {
  if (path.length < 2) return null;
  let total = 0;
  for (let i = 0; i < path.length - 1; i++) {
    const w = matrix[path[i]]?.[path[i + 1]];
    if (w === undefined || w >= limit) return null;
    total += w;
  }
  return total;
}

function fitnessScore(path, matrix, limit = 9999) {
  const w = pathWeight(path, matrix, limit);
  return w === null ? 0 : Math.max(0, limit - w);
}

if (require.main === module) {
  const matrix = { A: { B: 6, E: 1 }, E: { D: 1 }, D: { B: 2, C: 1 }, B: {}, C: {} };
  const w = pathWeight(["A", "E", "D", "C"], matrix);
  const f = fitnessScore(["A", "E", "D", "C"], matrix);
  assert.strictEqual(w, 3);
  assert.strictEqual(f, 9996);
  console.log(`[PASS] JS Genetic Algorithm Math Library | Path A-E-D-C weight=${w}, fitness=${f}`);
}

module.exports = { pathWeight, fitnessScore };
