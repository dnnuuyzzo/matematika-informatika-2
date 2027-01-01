const assert = require("assert");
const sa = require("./LIBRARY - (Simulated Annealing) Math Library.js");

assert(Math.abs(sa.dist2D([0, 0], [3, 4]) - 5.0) < 1e-12);
const res = sa.simulatedAnnealing((p) => sa.dist2D(p, [15, 25]) ** 2, [2, 2]);
assert(res.bestCost < 1.0);
console.log(`[PASS] JS Test Simulated Annealing | best=[${res.best.map((v) => v.toFixed(2)).join(", ")}]`);
