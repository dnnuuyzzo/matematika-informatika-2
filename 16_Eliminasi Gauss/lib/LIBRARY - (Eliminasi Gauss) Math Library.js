"use strict";

function salinMatriks(matriks) {
  return matriks.map((baris) => baris.map(Number));
}

function buatAugmented(A, b) {
  if (A.length === 0 || A.length !== b.length) {
    throw new Error("Dimensi A dan b tidak sesuai.");
  }
  return A.map((baris, i) => [...baris.map(Number), Number(b[i])]);
}

function selesaikanSpl(A, b, tol = 1e-12) {
  const n = A.length;
  const M = buatAugmented(A, b);

  for (let i = 0; i < n; i += 1) {
    let pivotRow = i;
    for (let r = i + 1; r < n; r += 1) {
      if (Math.abs(M[r][i]) > Math.abs(M[pivotRow][i])) {
        pivotRow = r;
      }
    }
    if (Math.abs(M[pivotRow][i]) < tol) {
      throw new Error(`Pivot kolom ${i + 1} mendekati nol.`);
    }
    if (pivotRow !== i) {
      [M[i], M[pivotRow]] = [M[pivotRow], M[i]];
    }
    const pivot = M[i][i];
    for (let r = i + 1; r < n; r += 1) {
      const faktor = M[r][i] / pivot;
      for (let c = i; c <= n; c += 1) {
        M[r][c] -= faktor * M[i][c];
      }
    }
  }

  const solusi = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i -= 1) {
    let sum = 0;
    for (let j = i + 1; j < n; j += 1) {
      sum += M[i][j] * solusi[j];
    }
    solusi[i] = (M[i][n] - sum) / M[i][i];
  }
  return solusi;
}

function cekResidu(A, b, solusi) {
  return Math.max(
    ...A.map((baris, i) => {
      const ax = baris.reduce((acc, v, j) => acc + v * solusi[j], 0);
      return Math.abs(ax - b[i]);
    })
  );
}

if (require.main === module) {
  const A = [[1, 1, 1], [2, 3, 1], [1, 2, 3]];
  const b = [6, 14, 14];
  const x = selesaikanSpl(A, b);
  const res = cekResidu(A, b, x);
  if (res >= 1e-10) {
    throw new Error(`Residu terlalu besar: ${res}`);
  }
  console.log(`[PASS] JS Eliminasi Gauss Math Library | solusi=[${x.map((v) => v.toFixed(2)).join(", ")}], residu=${res.toExponential(2)}`);
}

module.exports = { salinMatriks, buatAugmented, selesaikanSpl, cekResidu };
