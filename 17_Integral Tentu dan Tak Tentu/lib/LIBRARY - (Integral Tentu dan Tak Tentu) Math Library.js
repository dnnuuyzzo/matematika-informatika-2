"use strict";

function antiturunanPolinomial(koefisien) {
  return [0, ...koefisien.map((c, i) => c / (i + 1))];
}

function evaluasiPolinomial(koefisien, x) {
  let hasil = 0;
  for (let i = koefisien.length - 1; i >= 0; i -= 1) {
    hasil = hasil * x + koefisien[i];
  }
  return hasil;
}

function integralTentuPolinomial(koefisien, a, b) {
  const anti = antiturunanPolinomial(koefisien);
  return evaluasiPolinomial(anti, b) - evaluasiPolinomial(anti, a);
}

function integralSimpson(f, a, b, n = 1000) {
  let pias = n < 2 ? 2 : n;
  if (pias % 2 === 1) pias += 1;
  const dx = (b - a) / pias;
  let total = f(a) + f(b);
  for (let i = 1; i < pias; i += 1) {
    const bobot = i % 2 === 1 ? 4 : 2;
    total += bobot * f(a + i * dx);
  }
  return (total * dx) / 3;
}

function volumeCakram(f, a, b, n = 1000) {
  return Math.PI * integralSimpson((x) => f(x) ** 2, a, b, n);
}

function volumeKulitTabung(f, a, b, n = 1000) {
  return 2 * Math.PI * integralSimpson((x) => x * f(x), a, b, n);
}

if (require.main === module) {
  const poly = integralTentuPolinomial([0, 0, 3], 0, 2);
  const cakram = volumeCakram((x) => x * x, 0, 2, 1000);
  const eksak = (32 / 5) * Math.PI;
  if (Math.abs(poly - 8) > 1e-10 || Math.abs(cakram - eksak) > 1e-8) {
    throw new Error("Verifikasi JS Integral Tentu dan Tak Tentu gagal.");
  }
  console.log(`[PASS] JS Integral Tentu Math Library | poly=${poly}, cakram=${cakram.toFixed(4)}`);
}

module.exports = {
  antiturunanPolinomial,
  evaluasiPolinomial,
  integralTentuPolinomial,
  integralSimpson,
  volumeCakram,
  volumeKulitTabung,
};
