const assert = require("assert");
const { fft } = require("./LIBRARY - (Fast Fourier Transform) Math Library.js");

const N = 512;
const target = 32;
const sig = Array.from({ length: N }, (_, n) => Math.sin((2 * Math.PI * target * n) / N));
const mag = fft(sig).slice(0, N / 2).map((c) => Math.hypot(c.re, c.im));
const peak = mag.reduce((best, val, idx, arr) => (val > arr[best] ? idx : best), 0);
assert.strictEqual(peak, target);
console.log(`[PASS] JS Test FFT | Peak bin=${peak} Hz`);
