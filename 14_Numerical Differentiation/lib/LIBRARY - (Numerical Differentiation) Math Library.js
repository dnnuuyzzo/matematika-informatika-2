// Custom Numerical Differentiation Math Library (Node.js)
const assert = require("assert");

const diffForward = (data, dt = 1) => data.slice(0, -1).map((v, i) => (data[i + 1] - v) / dt);

function diffCentral(data, dt = 1) {
  if (data.length < 3) return diffForward(data, dt);
  const res = [(data[1] - data[0]) / dt];
  for (let i = 1; i < data.length - 1; i++) {
    res.push((data[i + 1] - data[i - 1]) / (2 * dt));
  }
  res.push((data[data.length - 1] - data[data.length - 2]) / dt);
  return res;
}

if (require.main === module) {
  const y = [0, 1, 4, 9, 16]; // f(x) = x^2 at x=0..4
  const df = diffForward(y, 1);
  const dc = diffCentral(y, 1);
  assert.deepStrictEqual(df, [1, 3, 5, 7]);
  assert.strictEqual(dc[2], 4); // exact derivative 2*x at x=2
  console.log(`[PASS] JS Numerical Differentiation Math Library | central f'(2)=${dc[2]} (exact 4)`);
}

module.exports = { diffForward, diffCentral };
