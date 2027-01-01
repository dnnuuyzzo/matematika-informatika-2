// Custom K-Means Clustering Math Library (Node.js)
const assert = require("assert");

const dist2D = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

function kMeans2D(points, k = 2, maxIter = 50) {
  let centroids = points.slice(0, k).map((p) => p.slice());
  let labels = new Array(points.length).fill(0);

  for (let it = 0; it < maxIter; it++) {
    labels = points.map((p) => {
      let best = 0;
      let bestD = Infinity;
      centroids.forEach((c, idx) => {
        const d = dist2D(p, c);
        if (d < bestD) { bestD = d; best = idx; }
      });
      return best;
    });

    const nextC = centroids.map((c, j) => {
      const members = points.filter((_, i) => labels[i] === j);
      if (!members.length) return c;
      return [
        members.reduce((s, p) => s + p[0], 0) / members.length,
        members.reduce((s, p) => s + p[1], 0) / members.length,
      ];
    });
    const shift = Math.max(...nextC.map((c, j) => dist2D(c, centroids[j])));
    centroids = nextC;
    if (shift < 1e-6) break;
  }
  return { labels, centroids };
}

if (require.main === module) {
  const pts = [[0, 0], [0.5, 0.2], [10, 10], [10.4, 9.8]];
  const { labels, centroids } = kMeans2D(pts, 2);
  assert.strictEqual(labels[0], labels[1]);
  assert.strictEqual(labels[2], labels[3]);
  assert.notStrictEqual(labels[0], labels[2]);
  console.log(`[PASS] JS K-Means Math Library | C0=[${centroids[0].map((v) => v.toFixed(2))}], C1=[${centroids[1].map((v) => v.toFixed(2))}]`);
}

module.exports = { dist2D, kMeans2D };
