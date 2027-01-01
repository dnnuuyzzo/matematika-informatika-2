/**
 * TEST - (Gradient Descent) Math Library.js
 * Pengujian otomatis untuk pustaka matematis Regresi Linear & Gradient Descent (Node.js).
 */

const assert = require("assert");
const gd = require("./LIBRARY - (Gradient Descent) Math Library.js");

const rp = gd.usdOzToIdrGram(2447.67, 15975.54);
assert(Math.abs(rp - 1257185) < 1.0, "Konversi harga emas tidak sesuai");

const xRaw = [0, 3, 4, 5, 6, 7];
const yRaw = [1257185, 1284573, 1287012, 1291932, 1316541, 1316186];
const zx = gd.zscoreFitTransform(xRaw);
const zy = gd.zscoreFitTransform(yRaw);

assert(Math.abs(gd.computeMean(zx.normalized)) < 1e-12, "Mean Z-score harus 0");
assert(Math.abs(gd.computeStd(zx.normalized) - 1.0) < 1e-12, "Std Z-score harus 1");

const { w, b, lossHistory } = gd.trainLinearRegressionGD(zx.normalized, zy.normalized, 0.05, 500);
const predNorm = gd.predictLinear(zx.normalized, w, b);
const predIdr = gd.zscoreInverse(predNorm, zy.mean, zy.std);
const r2 = gd.r2Score(yRaw, predIdr);
const mse = gd.meanSquaredError(yRaw, predIdr);

assert(lossHistory[lossHistory.length - 1] < lossHistory[0], "Loss harus menurun");
assert(w > 0.9 && r2 > 0.85, "Regresi harus menangkap tren kenaikan");

const minRes = gd.minimize1D((x) => (x - 3) ** 2 + 2, (x) => 2 * (x - 3), -4, 0.2, 50);
assert(Math.abs(minRes.xOpt - 3.0) < 1e-6, "Minimize 1D harus konvergen ke x=3");

console.log(
  `[PASS] JS Test Gradient Descent Linear Regression | w=${w.toFixed(6)} | R2=${r2.toFixed(4)} | MSE=${mse.toFixed(2)}`
);
