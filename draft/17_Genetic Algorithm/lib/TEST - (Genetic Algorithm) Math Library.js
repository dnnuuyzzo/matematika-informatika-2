const assert = require("assert");
const ga = require("./LIBRARY - (Genetic Algorithm) Math Library.js");

const M = { A: { E: 1, B: 6 }, E: { A: 1, D: 1 }, D: { E: 1, C: 1 }, B: { A: 6, C: 2 }, C: { B: 2, D: 1 } };
const w = ga.pathWeight(["A", "E", "D", "C"], M);
assert.strictEqual(w, 3);
assert.strictEqual(ga.fitnessScore(["A", "E", "D", "C"], M), 9996);
console.log(`[PASS] JS Test Genetic Algorithm | Weight=${w}, Fitness=${ga.fitnessScore(["A", "E", "D", "C"], M)}`);
