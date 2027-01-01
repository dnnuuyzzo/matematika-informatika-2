const assert = require("assert");
const nd = require("./LIBRARY - (Numerical Differentiation) Math Library.js");

const data = [0, 1, 4, 9, 16];
const df = nd.diffForward(data, 1.0);
const dc = nd.diffCentral(data, 1.0);
assert.deepStrictEqual(df, [1, 3, 5, 7]);
assert.strictEqual(dc[2], 4.0);
console.log(`[PASS] JS Test Numerical Differentiation | central f'(2)=${dc[2]}`);
