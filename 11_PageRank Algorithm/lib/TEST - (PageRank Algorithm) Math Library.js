const assert = require("assert");
const pr = require("./LIBRARY - (PageRank Algorithm) Math Library.js");

const G = pr.buildGoogleMatrix([[0, 1, 0], [1, 0, 1], [1, 0, 0]], 0.85);
const res = pr.powerIteration(G, 200, 1e-9);
const sum = res.scores.reduce((a, b) => a + b, 0);
assert(Math.abs(sum - 1.0) < 1e-9);
console.log(`[PASS] JS Test PageRank | scores=[${res.scores.map((v) => v.toFixed(4)).join(", ")}]`);
