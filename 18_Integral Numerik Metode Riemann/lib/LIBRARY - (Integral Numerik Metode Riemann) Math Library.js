"use strict";

function riemannKiri(f, a, b, n) {
  const h = (b - a) / n;
  let total = 0;
  for (let i = 0; i < n; i += 1) total += f(a + i * h);
  return total * h;
}

function riemannKanan(f, a, b, n) {
  const h = (b - a) / n;
  let total = 0;
  for (let i = 1; i <= n; i += 1) total += f(a + i * h);
  return total * h;
}

function riemannTengah(f, a, b, n) {
  const h = (b - a) / n;
  let total = 0;
  for (let i = 0; i < n; i += 1) total += f(a + (i + 0.5) * h);
  return total * h;
}

function hitungLuasTrapesiumDiskret(tinggiY, lebarH) {
  const internal = tinggiY.slice(1, -1).reduce((acc, v) => acc + v, 0);
  return (lebarH / 2) * (tinggiY[0] + 2 * internal + tinggiY[tinggiY.length - 1]);
}

if (require.main === module) {
  const f = (x) => x * x;
  const tengah = riemannTengah(f, 0, 1, 500);
  const eksak = 1 / 3;
  if (Math.abs(tengah - eksak) > 1e-5) {
    throw new Error(`Galat terlalu besar: ${tengah}`);
  }
  console.log(`[PASS] JS Integral Riemann Math Library | riemann_tengah=${tengah.toFixed(6)} (eksak=${eksak.toFixed(6)})`);
}

module.exports = { riemannKiri, riemannKanan, riemannTengah, hitungLuasTrapesiumDiskret };
