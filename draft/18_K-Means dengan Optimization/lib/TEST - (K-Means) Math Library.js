const assert = require("assert");
const km = require("./LIBRARY - (K-Means) Math Library.js");

assert(Math.abs(km.dist2D([1, 1], [4, 5]) - 5.0) < 1e-12);
const pts = [[0, 0], [0.5, 0.2], [10, 10], [10.4, 9.8]];
const res = km.kMeans2D(pts, 2);
assert.strictEqual(res.labels[0], res.labels[1]);
assert.strictEqual(res.labels[2], res.labels[3]);
assert.notStrictEqual(res.labels[0], res.labels[2]);
console.log(`[PASS] JS Test K-Means | Labels=[${res.labels.join(",")}]`);
