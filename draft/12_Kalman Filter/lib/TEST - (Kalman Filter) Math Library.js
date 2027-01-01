const assert = require("assert");
const { KalmanFilter1D } = require("./LIBRARY - (Kalman Filter) Math Library.js");

const kf = new KalmanFilter1D(1e-4, 0.1, 9.8, 1.0);
const est = kf.filterBatch([10.4, 9.5, 10.6, 9.7, 10.2, 9.8, 10.1, 9.9]);
assert(Math.abs(est[est.length - 1] - 10.0) < 0.3);
console.log(`[PASS] JS Test Kalman Filter | Final est=${est[est.length - 1].toFixed(4)}`);
