clear;
clc;

// 1. Inisialisasi waktu
t = 0;
tmak = 2*%pi;
h = 0.001;

// 2. Menghitung jumlah iterasi
N = floor((tmak-t)/h);

// 3. Menentukan parameter pegas
k = 10;
m = 0.1;

// 4. Menentukan kondisi awal
x = 0.2;
v = 0;
a = -k/m*x;

// 5. Menyimpan data awal
xp = zeros(1, N+1);
yp = zeros(1, N+1);

xp(1) = t;
yp(1) = x;

// 6. Perhitungan menggunakan Metode Euler
for i = 2:N+1

    x = x + h*v;
    v = v + h*a;
    a = -k/m*x;
    t = t + h;

    xp(i) = t;
    yp(i) = x;

end;

// 7. Menampilkan grafik
plot(xp, yp);
xgrid();

xtitle("Simulasi Gerak Pegas dengan Metode Euler", ...
       "Waktu (s)", "Simpangan (m)");
