// Custom Kalman Filter 1D Math Library (Node.js)
const assert = require("assert");

class KalmanFilter1D {
  constructor(q = 1e-5, r = 1e-3, x0 = 0, p0 = 1) {
    this.q = q;
    this.r = r;
    this.x = x0;
    this.p = p0;
  }

  update(z) {
    const pPred = this.p + this.q;
    const gain = pPred / (pPred + this.r);
    this.x = this.x + gain * (z - this.x);
    this.p = (1 - gain) * pPred;
    return this.x;
  }

  filterBatch(measurements) {
    return measurements.map((z) => this.update(z));
  }
}

if (require.main === module) {
  const trueVal = 10;
  const noisy = [10.4, 9.5, 10.6, 9.7, 10.2, 9.8, 10.1, 9.9];
  const kf = new KalmanFilter1D(1e-4, 0.1, noisy[0], 1);
  const est = kf.filterBatch(noisy);
  const errLast = Math.abs(est[est.length - 1] - trueVal);
  assert(errLast < 0.3, "Kalman filter should smooth toward true value");
  console.log(`[PASS] JS Kalman Filter Math Library | Final est=${est[est.length - 1].toFixed(4)} (true=${trueVal})`);
}

module.exports = { KalmanFilter1D };
