// =============================================================================
// SIMULASI - (Euler Method) Simulasi Gerak Pegas.sce
// Implementasi Metode Euler Eksplisit pada Gerak Harmonik Pegas di Scilab.
//
// RUMUS MATEMATIS:
//   Hukum Hooke & Hukum II Newton : m * (d^2x / dt^2) = -k * x
//   Sistem PDB Orde 1             : dx/dt = v,   dv/dt = a = -(k / m) * x
//   Iterasi Metode Euler          :
//       x_{i+1} = x_i + h * v_i
//       v_{i+1} = v_i + h * a_i
//       a_{i+1} = -(k / m) * x_{i+1}
//       t_{i+1} = t_i + h
//   Solusi Analitik Eksak         : x(t) = x_0 * cos(sqrt(k / m) * t)
// =============================================================================

clear;
clc;

function [xp, yp, rmse] = simulasi_pegas_euler(h, k, m, x0, v0, tmak)
    // Menjalankan simulasi gerak pegas Metode Euler dan menghitung RMSE vs eksak
    N = floor(tmak / h);
    t = 0;
    x = x0;
    v = v0;
    a = -(k / m) * x;

    xp = zeros(1, N + 1);
    yp = zeros(1, N + 1);
    xp(1) = t;
    yp(1) = x;

    for i = 2:(N + 1)
        x = x + h * v;
        v = v + h * a;
        a = -(k / m) * x;
        t = t + h;

        xp(i) = t;
        yp(i) = x;
    end

    omega = sqrt(k / m);
    y_eksak = x0 * cos(omega * xp);
    rmse = sqrt(mean((yp - y_eksak).^2));
endfunction

// 1. Parameter sistem pegas dan kondisi awal
tmak = 2 * %pi;
k    = 10;      // Konstanta pegas (N/m)
m    = 0.1;     // Massa benda (kg)
x0   = 0.2;     // Simpangan awal (m)
v0   = 0;       // Kecepatan awal (m/s)

// 2. Uji variasi langkah waktu h = 0.1, 0.001, dan 0.00001
daftar_h = [0.1, 0.001, 0.00001];

mprintf("=== SIMULASI GERAK PEGAS METODE EULER (SCILAB) ===\n");
mprintf("Parameter: k = %.1f N/m | m = %.1f kg | x0 = %.2f m | t_max = %.4f s\n\n", k, m, x0, tmak);

for idx = 1:length(daftar_h)
    h_uji = daftar_h(idx);
    [xp, yp, rmse] = simulasi_pegas_euler(h_uji, k, m, x0, v0, tmak);

    mprintf("Langkah h = %g | Iterasi = %d | Simpangan maks = %.6f m | RMSE = %.3e m\n", ...
            h_uji, length(xp) - 1, max(abs(yp)), rmse);

    // Tampilkan setiap variasi h pada jendela grafik terpisah
    scf(idx - 1);
    clf();
    plot(xp, yp, "b-");
    xgrid();
    xtitle(msprintf("Simulasi Gerak Pegas Metode Euler (h = %g)", h_uji), ...
           "Waktu (s)", "Simpangan (m)");
end
