// Custom Simulated Annealing Math Library (Node.js)
const assert = require("assert");

const dist2D = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

function simulatedAnnealing(costFn, initialPos, opts = {}) {
  const { tInit = 100, tMin = 0.5, alpha = 0.92, iterPerTemp = 80, step = 4 } = opts;
  let curr = initialPos.slice();
  let currCost = costFn(curr);
  let best = curr.slice();
  let bestCost = currCost;
  let temp = tInit;
  let seed = 42;
  const rand = () => ((seed = (1664525 * seed + 1013904223) % 4294967296) / 4294967296);

  while (temp > tMin) {
    for (let i = 0; i < iterPerTemp; i++) {
      const next = [
        Math.max(0, Math.min(40, curr[0] + (rand() * 2 - 1) * step)),
        Math.max(0, Math.min(40, curr[1] + (rand() * 2 - 1) * step)),
      ];
      const nextCost = costFn(next);
      const delta = nextCost - currCost;
      if (delta < 0 || rand() < Math.exp(-delta / temp)) {
        curr = next;
        currCost = nextCost;
        if (nextCost < bestCost) {
          best = next;
          bestCost = nextCost;
        }
      }
    }
    temp *= alpha;
  }
  return { best, bestCost };
}

if (require.main === module) {
  const target = [15, 25];
  const { best, bestCost } = simulatedAnnealing((p) => dist2D(p, target) ** 2, [0, 0]);
  assert(bestCost < 1.0, "SA did not converge near target");
  console.log(`[PASS] JS Simulated Annealing Math Library | best=[${best.map((v) => v.toFixed(2)).join(", ")}], cost=${bestCost.toFixed(4)}`);
}

module.exports = { dist2D, simulatedAnnealing };
