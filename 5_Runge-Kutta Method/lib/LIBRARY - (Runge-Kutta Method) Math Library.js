/**
 * Library Matematis Mandiri: Metode Runge-Kutta Orde 4 (RK4) dan Simulasi Proyektil 2D.
 *
 * Menyediakan implementasi mandiri PDB skalar dan sistem PDB vektor untuk Metode RK4
 * klasik beserta pembanding Euler, RK2 Heun, dan RK3 Kutta, model lintasan peluru 2D
 * pada medan gravitasi ideal maupun hambatan udara kuadratik non-linear, solusi analitik
 * ideal, serta estimasi orde konvergensi empiris.
 *
 * RUMUS MATEMATIS:
 * - RK4 Klasik (4 tahap, galat lokal O(h^5), global O(h^4)):
 *     k1 = f(t_n, y_n)
 *     k2 = f(t_n + h/2, y_n + (h/2) * k1)
 *     k3 = f(t_n + h/2, y_n + (h/2) * k2)
 *     k4 = f(t_n + h,   y_n + h * k3)
 *     y_{n+1} = y_n + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)
 * - Proyektil 2D dengan hambatan kuadratik (state = [x, y, vx, vy]):
 *     dx/dt = vx,  dy/dt = vy
 *     dvx/dt = -(cd/m) * v * vx,  dvy/dt = -g - (cd/m) * v * vy,  v = sqrt(vx^2 + vy^2)
 */

"use strict";

/** Satu langkah Euler Eksplisit skalar (Orde 1). */
function eulerScalarStep(f, x, y, h) {
  if (!(h > 0)) throw new Error("Ukuran langkah h harus positif.");
  return y + h * f(x, y);
}

/** Satu langkah RK2 Heun skalar (Orde 2). */
function rk2ScalarStep(f, x, y, h) {
  if (!(h > 0)) throw new Error("Ukuran langkah h harus positif.");
  const k1 = f(x, y);
  const k2 = f(x + h, y + h * k1);
  return y + 0.5 * h * (k1 + k2);
}

/** Satu langkah RK3 Klasik Kutta skalar (Orde 3). */
function rk3ScalarStep(f, x, y, h) {
  if (!(h > 0)) throw new Error("Ukuran langkah h harus positif.");
  const k1 = f(x, y);
  const k2 = f(x + 0.5 * h, y + 0.5 * h * k1);
  const k3 = f(x + h, y - h * k1 + 2.0 * h * k2);
  return y + (h / 6.0) * (k1 + 4.0 * k2 + k3);
}

/**
 * Satu langkah RK4 Klasik skalar (Orde 4).
 * RUMUS MATEMATIS: y_{n+1} = y_n + (h/6)*(k1 + 2*k2 + 2*k3 + k4)
 */
function rk4ScalarStep(f, x, y, h) {
  if (!(h > 0)) throw new Error("Ukuran langkah h harus positif.");
  const k1 = f(x, y);
  const k2 = f(x + 0.5 * h, y + 0.5 * h * k1);
  const k3 = f(x + 0.5 * h, y + 0.5 * h * k2);
  const k4 = f(x + h, y + h * k3);
  return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

/** Menyelesaikan PDB skalar pada [x0, xEnd] dengan metode euler/rk2/rk3/rk4. */
function solveOdeScalar(f, x0, y0, xEnd, h, method = "rk4") {
  if (!(h > 0) || !(xEnd > x0)) {
    throw new Error("Parameter interval atau langkah h tidak valid.");
  }
  const map = {
    euler: eulerScalarStep,
    rk2: rk2ScalarStep,
    rk3: rk3ScalarStep,
    rk4: rk4ScalarStep,
  };
  const stepFn = map[method.toLowerCase()];
  if (!stepFn) throw new Error(`Metode tidak dikenal: ${method}`);

  const nSteps = Math.max(1, Math.ceil((xEnd - x0) / h - 1e-12));
  const xs = [x0];
  const ys = [y0];
  let x = x0;
  let y = y0;
  for (let i = 0; i < nSteps; i += 1) {
    const xNext = i === nSteps - 1 ? xEnd : x0 + (i + 1) * h;
    y = stepFn(f, x, y, xNext - x);
    x = xNext;
    xs.push(x);
    ys.push(y);
  }
  return { xs, ys };
}

/** Satu langkah RK4 Klasik untuk sistem PDB vektor y' = f(t, y). */
function rk4SystemStep(fSys, t, y, h) {
  if (!(h > 0)) throw new Error("Ukuran langkah h harus positif.");
  const k1 = fSys(t, y);
  const y2 = y.map((v, i) => v + 0.5 * h * k1[i]);
  const k2 = fSys(t + 0.5 * h, y2);
  const y3 = y.map((v, i) => v + 0.5 * h * k2[i]);
  const k3 = fSys(t + 0.5 * h, y3);
  const y4 = y.map((v, i) => v + h * k3[i]);
  const k4 = fSys(t + h, y4);
  return y.map((v, i) => v + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
}

/** Model sistem PDB gerak proyektil 2D: [dx/dt, dy/dt, dvx/dt, dvy/dt]. */
function projectileOde(_t, state, g = 9.8, dragOverM = 0.0) {
  const [, , vx, vy] = state;
  if (dragOverM === 0.0) {
    return [vx, vy, 0.0, -g];
  }
  const speed = Math.hypot(vx, vy);
  return [vx, vy, -dragOverM * speed * vx, -g - dragOverM * speed * vy];
}

/** Rumus analitik eksak gerak proyektil di medan gravitasi ideal. */
function exactProjectileMetrics(v0, angleDeg, g = 9.8) {
  if (!(v0 > 0) || !(angleDeg > 0 && angleDeg < 90) || !(g > 0)) {
    throw new Error("Parameter proyektil ideal tidak valid.");
  }
  const rad = (angleDeg * Math.PI) / 180.0;
  const sinT = Math.sin(rad);
  return {
    rangeM: (v0 * v0 * Math.sin(2.0 * rad)) / g,
    maxHeightM: (v0 * v0 * sinT * sinT) / (2.0 * g),
    flightTimeS: (2.0 * v0 * sinT) / g,
  };
}

/** Mencari akar komponen state[idx] = 0 pada satu langkah fraksional RK4. */
function refineEventRoot(fSys, tLeft, sLeft, hFull, sRight, idx) {
  let a = 0.0;
  let b = hFull;
  let fa = sLeft[idx];
  let fb = sRight[idx];
  if (Math.abs(fb) <= 1e-12) return { t: tLeft + b, state: sRight };

  let hMid = (b * fa) / (fa - fb);
  let sMid = sRight;
  for (let iter = 0; iter < 30; iter += 1) {
    if (!(hMid > a + 1e-14 * hFull && hMid < b - 1e-14 * hFull)) {
      hMid = 0.5 * (a + b);
    }
    sMid = rk4SystemStep(fSys, tLeft, sLeft, hMid);
    const fMid = sMid[idx];
    if (Math.abs(fMid) <= 1e-12 || b - a <= 1e-13 * Math.max(1.0, hFull)) {
      return { t: tLeft + hMid, state: sMid };
    }
    if ((fa > 0 && fMid > 0) || (fa < 0 && fMid < 0)) {
      a = hMid;
      fa = fMid;
    } else {
      b = hMid;
      fb = fMid;
    }
    hMid = Math.abs(fa - fb) > 1e-15 ? a + ((b - a) * fa) / (fa - fb) : 0.5 * (a + b);
  }
  return { t: tLeft + hMid, state: sMid };
}

/** Mensimulasikan lintasan peluru 2D dengan RK4 sampai menumbuk tanah y = 0. */
function simulateProjectile(v0, angleDeg, h = 0.01, g = 9.8, dragOverM = 0.0, maxTime = 120.0) {
  if (!(v0 > 0) || !(angleDeg > 0 && angleDeg < 90) || !(h > 0) || !(g > 0) || dragOverM < 0) {
    throw new Error("Parameter simulasi proyektil tidak valid.");
  }
  const rad = (angleDeg * Math.PI) / 180.0;
  let state = [0.0, 0.0, v0 * Math.cos(rad), v0 * Math.sin(rad)];
  const fSys = (t, s) => projectileOde(t, s, g, dragOverM);

  let t = 0.0;
  let maxHeightM = 0.0;
  let peakFound = false;

  while (t < maxTime) {
    const nextState = rk4SystemStep(fSys, t, state, h);
    if (!peakFound && state[3] > 0 && nextState[3] <= 0) {
      const peak = refineEventRoot(fSys, t, state, h, nextState, 3);
      maxHeightM = peak.state[1];
      peakFound = true;
    }
    if (nextState[1] <= 0.0) {
      const hit = refineEventRoot(fSys, t, state, h, nextState, 1);
      return {
        rangeM: hit.state[0],
        maxHeightM,
        flightTimeS: hit.t,
      };
    }
    state = nextState;
    t += h;
  }
  throw new Error("Peluru belum menyentuh tanah dalam batas waktu maksimum.");
}

/** Estimasi orde konvergensi empiris p dari array langkah h dan galat. */
function estimateConvergenceOrder(hs, errors) {
  const pairwise = [];
  for (let i = 0; i < hs.length - 1; i += 1) {
    pairwise.push(Math.log(errors[i] / errors[i + 1]) / Math.log(hs[i] / hs[i + 1]));
  }
  const meanOrder = pairwise.reduce((acc, v) => acc + v, 0) / pairwise.length;
  return { pairwise, meanOrder };
}

module.exports = {
  eulerScalarStep,
  rk2ScalarStep,
  rk3ScalarStep,
  rk4ScalarStep,
  solveOdeScalar,
  rk4SystemStep,
  projectileOde,
  exactProjectileMetrics,
  simulateProjectile,
  estimateConvergenceOrder,
};
