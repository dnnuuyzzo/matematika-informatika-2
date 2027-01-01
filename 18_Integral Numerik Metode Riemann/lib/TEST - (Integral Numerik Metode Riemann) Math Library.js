const assert = require("assert");
const ir = require("./LIBRARY - (Integral Numerik Metode Riemann) Math Library.js");

const mid = ir.riemannTengah((x) => x * x, 0, 1, 1000);
assert(Math.abs(mid - 1 / 3) < 1e-6);
const trap = ir.hitungLuasTrapesiumDiskret([1.0, 2.0, 3.0], 1.0);
assert(Math.abs(trap - 4.0) < 1e-9);
console.log(`[PASS] JS Test Integral Riemann | midpoint=${mid.toFixed(6)}`);
