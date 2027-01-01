// Custom Fast Fourier Transform Math Library (Node.js)
const assert = require("assert");

function fft(x) {
  const N = x.length;
  if (N === 1) return [{ re: x[0].re ?? x[0], im: x[0].im ?? 0 }];
  const even = fft(x.filter((_, i) => i % 2 === 0));
  const odd = fft(x.filter((_, i) => i % 2 === 1));
  const out = new Array(N);
  for (let k = 0; k < N / 2; k++) {
    const angle = (-2 * Math.PI * k) / N;
    const wRe = Math.cos(angle);
    const wIm = Math.sin(angle);
    const tRe = wRe * odd[k].re - wIm * odd[k].im;
    const tIm = wRe * odd[k].im + wIm * odd[k].re;
    out[k] = { re: even[k].re + tRe, im: even[k].im + tIm };
    out[k + N / 2] = { re: even[k].re - tRe, im: even[k].im - tIm };
  }
  return out;
}

if (require.main === module) {
  const fs = 1024;
  const targetFreq = 64;
  const sig = Array.from({ length: fs }, (_, n) => Math.sin((2 * Math.PI * targetFreq * n) / fs));
  const spec = fft(sig).slice(0, fs / 2).map((c) => Math.hypot(c.re, c.im));
  const peakIdx = spec.reduce((best, val, idx, arr) => (val > arr[best] ? idx : best), 0);
  assert.strictEqual(peakIdx, targetFreq, "Peak bin mismatch");
  console.log(`[PASS] JS FFT Math Library | Detected frequency bin=${peakIdx} Hz (expected ${targetFreq} Hz)`);
}

module.exports = { fft };
