/**
 * LIBRARY - (Gradient Descent) Math Library.js
 * Pustaka matematis mandiri Regresi Linear, Normalisasi Z-Score, dan Optimasi Gradient Descent.
 *
 * RUMUS MATEMATIS:
 * - Konversi harga emas : Harga_{Rp/g} = (Harga_{USD/oz} * Kurs) / 31.1035
 * - Normalisasi Z-Score : x_norm = (x - mean) / std
 * - Model Linear        : y_hat = w * x + b
 * - MSE                 : MSE = (1 / n) * sum((y_i - y_hat_i)^2)
 * - Gradien MSE         : dMSE/dw = (2/n) * sum((y_hat_i - y_i) * x_i), dMSE/db = (2/n) * sum(y_hat_i - y_i)
 * - Update Parameter    : w <- w - alpha * dMSE/dw,  b <- b - alpha * dMSE/db
 */

const TROY_OUNCE_GRAMS = 31.1035;

/** Mengonversi harga USD per troy ounce menjadi Rupiah per gram. */
function usdOzToIdrGram(priceUsdOz, usdIdrRate) {
  if (priceUsdOz < 0 || usdIdrRate <= 0) {
    throw new Error("Harga USD/oz tidak boleh negatif dan kurs harus positif.");
  }
  return (priceUsdOz * usdIdrRate) / TROY_OUNCE_GRAMS;
}

/** Menghitung rata-rata aritmetika suatu array. */
function computeMean(values) {
  if (!values || values.length === 0) throw new Error("Array tidak boleh kosong.");
  return values.reduce((acc, v) => acc + v, 0) / values.length;
}

/** Menghitung standar deviasi populasi suatu array. */
function computeStd(values) {
  const mean = computeMean(values);
  const variance = values.reduce((acc, v) => acc + (v - mean) ** 2, 0) / values.length;
  return Math.sqrt(variance);
}

/** Mengestimasi parameter Z-score (mean dan std) lalu menormalisasi array. */
function zscoreFitTransform(values) {
  const mean = computeMean(values);
  const std = computeStd(values);
  if (std <= 1e-15) throw new Error("Standar deviasi mendekati nol.");
  return {
    mean,
    std,
    normalized: values.map((v) => (v - mean) / std),
  };
}

/** Menerapkan transformasi Z-score dengan parameter mean dan std yang sudah ada. */
function zscoreTransform(values, mean, std) {
  if (std <= 1e-15) throw new Error("Standar deviasi harus positif.");
  return values.map((v) => (v - mean) / std);
}

/** Mengembalikan data ternormalisasi ke skala asli: x = x_norm * std + mean. */
function zscoreInverse(valuesNorm, mean, std) {
  return valuesNorm.map((v) => v * std + mean);
}

/** Menghitung prediksi regresi linear y_hat = w * x + b. */
function predictLinear(xVals, w, b) {
  return xVals.map((x) => w * x + b);
}

/** Menghitung Mean Squared Error (MSE). */
function meanSquaredError(yTrue, yPred) {
  if (yTrue.length === 0 || yTrue.length !== yPred.length) {
    throw new Error("Panjang yTrue dan yPred harus sama dan tidak kosong.");
  }
  const sse = yTrue.reduce((acc, yt, i) => acc + (yt - yPred[i]) ** 2, 0);
  return sse / yTrue.length;
}

/** Menghitung koefisien determinasi R^2 = 1 - SSE / SST. */
function r2Score(yTrue, yPred) {
  const meanY = computeMean(yTrue);
  let sse = 0;
  let sst = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    sse += (yTrue[i] - yPred[i]) ** 2;
    sst += (yTrue[i] - meanY) ** 2;
  }
  return sst <= 1e-15 ? (sse <= 1e-15 ? 1.0 : 0.0) : 1.0 - sse / sst;
}

/** Melatih regresi linear 1 variabel menggunakan Batch Gradient Descent. */
function trainLinearRegressionGD(xVals, yVals, learningRate = 0.05, epochs = 1000) {
  if (xVals.length === 0 || xVals.length !== yVals.length) {
    throw new Error("Panjang xVals dan yVals harus sama dan tidak kosong.");
  }
  if (learningRate <= 0 || epochs <= 0) {
    throw new Error("Learning rate dan epochs harus positif.");
  }
  const n = xVals.length;
  let w = 0.0;
  let b = 0.0;
  const lossHistory = [];

  for (let ep = 0; ep < epochs; ep += 1) {
    const yPred = predictLinear(xVals, w, b);
    let dw = 0.0;
    let db = 0.0;
    for (let i = 0; i < n; i += 1) {
      const err = yPred[i] - yVals[i];
      dw += err * xVals[i];
      db += err;
    }
    dw *= 2.0 / n;
    db *= 2.0 / n;
    w -= learningRate * dw;
    b -= learningRate * db;
    lossHistory.push(meanSquaredError(yVals, predictLinear(xVals, w, b)));
  }

  return { w, b, lossHistory };
}

/** Meminimalkan fungsi skalar 1D menggunakan Gradient Descent. */
function minimize1D(f, gradF, x0, learningRate = 0.1, iterations = 60) {
  let x = x0;
  const history = [f(x)];
  for (let i = 0; i < iterations; i += 1) {
    x -= learningRate * gradF(x);
    history.push(f(x));
  }
  return { xOpt: x, fOpt: f(x), history };
}

module.exports = {
  usdOzToIdrGram,
  computeMean,
  computeStd,
  zscoreFitTransform,
  zscoreTransform,
  zscoreInverse,
  predictLinear,
  meanSquaredError,
  r2Score,
  trainLinearRegressionGD,
  minimize1D,
};
