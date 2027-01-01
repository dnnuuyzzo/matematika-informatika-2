"""
================================================================================
PROGRAM PEMBELAJARAN BERTAHAP:
RUNGE-KUTTA ORDE 2 (METODE HEUN) UNTUK OSILATOR HARMONIK TEREDAM
================================================================================
Berdasarkan Jurnal:
Wibowo, A. P., Hutasoit, E., Kanaya, N. S., Aritonang, A. P., & Rangkuti, Y. M. (2025).
"Implementasi Runge-Kutta Orde 2 dengan Metode Heun untuk Analisis Osilator Harmonik Teredam."
MATHunesa: Jurnal Ilmiah Matematika, Vol. 13, No. 02, hlm. 450-457.

Tujuan Program:
Membantu memahami teori, konsep matematika, dan mekanisme internal algoritma
dari tingkat paling dasar (Persamaan Diferensial Orde 1 & Metode Euler) hingga
tingkat penelitian di jurnal (Sistem Orde 2 Osilator Harmonik Teredam & Analisis Galat),
tanpa bergantung pada library solver otomatis (seperti scipy.integrate).

Catatan Penting (Temuan Detail dari Jurnal):
Di teks bagian Metode (hlm. 452) tertulis m = 5 kg, namun di kode Python pada
Gambar 3 (hlm. 454) dan hasil Tabel 1 (hlm. 455) yang sebenarnya dipakai adalah
m = 1.5 kg. Program ini menggunakan m = 1.5 kg agar hasil cocok dengan Tabel 1
dan Gambar 5 pada jurnal.

Library yang dibutuhkan: numpy, matplotlib
(Jalankan: pip install numpy matplotlib)
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
# TAHAP 1: INTUISI DASAR — METODE EULER VS METODE HEUN (1 VARIABEL / ORDE 1)
# ==============================================================================
# Sebelum masuk ke pegas-massa (orde 2), kita pahami dulu cara kerja Heun
# pada Persamaan Diferensial Biasa (PDB) orde 1 paling sederhana:
#     dy/dt = -0.5 * y, dengan kondisi awal y(0) = 10
# Solusi eksaknya adalah: y(t) = 10 * e^(-0.5 * t) (peluruhan eksponensial).

def contoh_ode_orde1(t, y):
    """Turunan dy/dt = -0.5 * y."""
    return -0.5 * y


def eksak_ode_orde1(t):
    """Solusi analitik (eksak) dari dy/dt = -0.5 * y, y(0) = 10."""
    return 10.0 * np.exp(-0.5 * t)


def tahap_1_euler_vs_heun_dasar():
    print("
" + "=" * 70)
    print("TAHAP 1: MEMAHAMI INTUISI METODE EULER VS HEUN (PDB ORDE 1)")
    print("=" * 70)

    t0, y0 = 0.0, 10.0
    h = 1.0  # Langkah waktu sengaja dibuat besar agar bedanya langsung terlihat
    n_langkah = 5

    # Inisialisasi list untuk menyimpan jejak perhitungan
    t_list = [t0]
    y_euler_list = [y0]
    y_heun_list = [y0]
    y_eksak_list = [eksak_ode_orde1(t0)]

    t = t0
    y_euler = y0
    y_heun = y0

    print(f"{'t':>4} | {'Eksak':>10} | {'Euler':>10} | {'Heun':>10} | {'Err Euler':>10} | {'Err Heun':>10}")
    print("-" * 70)
    print(f"{t:4.1f} | {y_eksak_list[0]:10.4f} | {y_euler:10.4f} | {y_heun:10.4f} | {0.0:10.4f} | {0.0:10.4f}")

    for _ in range(n_langkah):
        # 1. Metode Euler (hanya pakai kemiringan di awal interval)
        k1_euler = contoh_ode_orde1(t, y_euler)
        y_euler = y_euler + h * k1_euler

        # 2. Metode Heun (Prediktor-Korektor / RK2)
        #    a) k1: kemiringan di titik awal (t, y)
        k1 = contoh_ode_orde1(t, y_heun)
        #    b) Prediktor: tebak posisi akhir sementara dengan langkah Euler
        y_pred = y_heun + h * k1
        #    c) k2: kemiringan di titik tebakan (t + h, y_pred)
        k2 = contoh_ode_orde1(t + h, y_pred)
        #    d) Korektor: rata-ratakan kemiringan awal (k1) dan akhir (k2)
        y_heun = y_heun + (h / 2.0) * (k1 + k2)

        t = t + h
        y_eksak = eksak_ode_orde1(t)

        t_list.append(t)
        y_euler_list.append(y_euler)
        y_heun_list.append(y_heun)
        y_eksak_list.append(y_eksak)

        err_euler = abs(y_eksak - y_euler)
        err_heun = abs(y_eksak - y_heun)
        print(f"{t:4.1f} | {y_eksak:10.4f} | {y_euler:10.4f} | {y_heun:10.4f} | {err_euler:10.4f} | {err_heun:10.4f}")

    print("
Intuisi:")
    print("- Euler meleset jauh karena berasumsi kemiringan di awal berlaku lurus terus.")
    print("- Heun jauh lebih dekat ke nilai eksak karena mengoreksi tebakan dengan")
    print("  rata-rata kemiringan awal (k1) dan akhir (k2) -> konsep aturan trapesium.")

    return np.array(t_list), np.array(y_eksak_list), np.array(y_euler_list), np.array(y_heun_list)


# ==============================================================================
# TAHAP 2: MEMECAH PERSAMAAN ORDE 2 (OSILATOR HARMONIK TEREDAM) MENJADI ORDE 1
# ==============================================================================
# Persamaan fisika di jurnal (Persamaan 1, hlm. 451):
#     m * d²x/dt² + b * dx/dt + k * x = 0
#
# Karena Metode Heun hanya bekerja pada PDB orde 1, kita pecah menjadi 2 variabel
# keadaan (state vector) y = [x, v]:
#     y[0] = x (posisi / simpangan)
#     y[1] = v (kecepatan = dx/dt)
#
# Sehingga sistem PDB orde 1-nya menjadi:
#     dx/dt = v
#     dv/dt = -(b/m) * v - (k/m) * x

def sistem_osilator(t, y, m, k, b):
    """
    Menghitung turunan [dx/dt, dv/dt] untuk sistem pegas-massa teredam.
    Parameter:
        t : waktu saat ini (tidak dipakai eksplisit karena sistem otonom)
        y : array/list berisi [x, v]
        m : massa benda (kg)
        k : konstanta pegas (N/m)
        b : koefisien redaman (kg/s)
    """
    x, v = y[0], y[1]
    dxdt = v
    dvdt = -(b / m) * v - (k / m) * x
    return np.array([dxdt, dvdt], dtype=float)


def cek_jenis_redaman(m, k, b):
    """
    Menentukan klasifikasi redaman berdasarkan diskriminan D = b^2 - 4*k*m
    (sesuai Persamaan 1, hlm. 451 jurnal).
    """
    D = b**2 - 4 * k * m
    if D > 0:
        jenis = "Overdamped (Redaman Super Kritis)"
    elif D == 0:
        jenis = "Critically Damped (Redaman Kritis)"
    else:
        jenis = "Underdamped (Redaman Sub Kritis / Berosilasi)"
    return D, jenis


def solusi_eksak_underdamped(t, m, k, b, x0, v0):
    """
    Solusi analitik (eksak) untuk kasus underdamped (b^2 - 4*k*m < 0):
        omega_d = sqrt(k/m - (b / (2*m))^2)
        x(t)    = exp(-b*t / (2*m)) * (A*cos(omega_d*t) + B*sin(omega_d*t))
    dengan A = x0 dan B = (v0 + (b / (2*m)) * x0) / omega_d.
    """
    gamma = b / (2.0 * m)
    omega_d = np.sqrt((k / m) - gamma**2)
    A = x0
    B = (v0 + gamma * x0) / omega_d
    return np.exp(-gamma * t) * (A * np.cos(omega_d * t) + B * np.sin(omega_d * t))


# ==============================================================================
# TAHAP 3: IMPLEMENTASI ALGORITMA HEUN (RK2) & PEMBANDING RK4 DARI NOL
# ==============================================================================

def heun_method_from_scratch(f, y0, t0, tf, h, *args):
    """
    Implementasi Metode Heun (Runge-Kutta Orde 2) dari nol.
    Rumus umum RK2: y_{i+1} = y_i + (a1*k1 + a2*k2)*h
    Pada Metode Heun: a1 = 1/2, a2 = 1/2, p1 = 1, q11 = 1.
    """
    n_steps = int(round((tf - t0) / h))
    t_values = np.linspace(t0, tf, n_steps + 1)
    y_values = np.zeros((n_steps + 1, len(y0)), dtype=float)
    y_values[0] = np.array(y0, dtype=float)

    for i in range(n_steps):
        t = t_values[i]
        y = y_values[i]

        k1 = f(t, y, *args)             # Kemiringan di awal interval
        y_pred = y + h * k1             # Prediksi posisi sementara (Euler)
        k2 = f(t + h, y_pred, *args)    # Kemiringan di akhir interval (hasil prediksi)

        y_values[i + 1] = y + (h / 2.0) * (k1 + k2)  # Koreksi rata-rata

    return t_values, y_values


def rk4_method_from_scratch(f, y0, t0, tf, h, *args):
    """
    Implementasi Runge-Kutta Orde 4 (RK4) dari nol.
    Sesuai saran di bagian Penutup jurnal (hlm. 456), RK4 digunakan sebagai
    pembanding untuk melihat seberapa besar peningkatan akurasi dari orde 2 ke orde 4.
    """
    n_steps = int(round((tf - t0) / h))
    t_values = np.linspace(t0, tf, n_steps + 1)
    y_values = np.zeros((n_steps + 1, len(y0)), dtype=float)
    y_values[0] = np.array(y0, dtype=float)

    for i in range(n_steps):
        t = t_values[i]
        y = y_values[i]

        k1 = f(t, y, *args)
        k2 = f(t + 0.5 * h, y + 0.5 * h * k1, *args)
        k3 = f(t + 0.5 * h, y + 0.5 * h * k2, *args)
        k4 = f(t + h, y + h * k3, *args)

        y_values[i + 1] = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return t_values, y_values


def hitung_galat_persen(eksak, numerik):
    """Menghitung galat relatif (%) sesuai rumus di Gambar 4 jurnal."""
    return ((eksak - numerik) / eksak) * 100.0


def tahap_2_dan_3_replikasi_jurnal():
    print("
" + "=" * 70)
    print("TAHAP 2 & 3: REPLIKASI SIMULASI JURNAL (HEUN VS EKSAK)")
    print("=" * 70)

    # Parameter sesuai Gambar 3 & 4 jurnal (hlm. 454)
    m = 1.5    # massa (kg) -> di teks hlm. 452 tertulis 5 kg, namun di kode & Tabel 1 = 1.5 kg
    k = 26.8   # konstanta pegas (N/m)
    b = 0.9    # koefisien redaman (kg/s)
    x0 = 0.56  # simpangan awal (m)
    v0 = 10.0  # kecepatan awal (m/s)
    t0, tf = 0.0, 20.0
    h = 0.1    # langkah waktu (detik)

    D, jenis = cek_jenis_redaman(m, k, b)
    print(f"Parameter: m={m} kg, k={k} N/m, b={b} kg/s | x0={x0} m, v0={v0} m/s, h={h} s")
    print(f"Cek diskriminan b^2 - 4km = {D:.2f} -> {jenis}
")

    t_vals, y_heun = heun_method_from_scratch(sistem_osilator, [x0, v0], t0, tf, h, m, k, b)
    x_heun = y_heun[:, 0]
    x_eksak = solusi_eksak_underdamped(t_vals, m, k, b, x0, v0)
    err_persen = hitung_galat_persen(x_eksak, x_heun)

    print(f"{'t (s)':>6} | {'Heun (x)':>11} | {'Eksak (x)':>11} | {'Galat Relatif (%)':>18}")
    print("-" * 55)
    for i in range(len(t_vals)):
        if np.isclose(t_vals[i] % 1.0, 0.0) or np.isclose(t_vals[i] % 1.0, 1.0):
            print(f"{t_vals[i]:6.1f} | {x_heun[i]:11.6f} | {x_eksak[i]:11.6f} | {err_persen[i]:18.6f}")

    return t_vals, x_heun, x_eksak, err_persen, (m, k, b, x0, v0, t0, tf, h)


# ==============================================================================
# TAHAP 4: EKSPERIMEN KECIL — PENGARUH LANGKAH WAKTU (h) & PERBANDINGAN RK4
# ==============================================================================

def tahap_4_eksperimen(params):
    m, k, b, x0, v0, t0, tf, _ = params

    print("
" + "=" * 70)
    print("TAHAP 4: EKSPERIMEN MEMPERKECIL LANGKAH WAKTU (h) & RK4")
    print("=" * 70)
    print("Di jurnal disimpulkan bahwa akurasi Heun dapat ditingkatkan dengan:")
    print("1) Memperkecil langkah waktu h (karena galat global RK2 adalah O(h^2))")
    print("2) Menggunakan metode orde lebih tinggi seperti RK4 (galat global O(h^4))
")

    hasil_eksperimen = {}
    daftar_h = [0.1, 0.05, 0.01]

    print(f"{'Metode':<18} | {'h (s)':>6} | {'Max |Galat Abs| (m)':>20} | {'|Galat Abs| di t=20s':>20}")
    print("-" * 72)

    for h_uji in daftar_h:
        t_v, y_h = heun_method_from_scratch(sistem_osilator, [x0, v0], t0, tf, h_uji, m, k, b)
        x_e = solusi_eksak_underdamped(t_v, m, k, b, x0, v0)
        abs_err = np.abs(x_e - y_h[:, 0])
        hasil_eksperimen[f"Heun (h={h_uji})"] = (t_v, y_h[:, 0], abs_err)
        print(f"{'Heun (RK2)':<18} | {h_uji:6.2f} | {np.max(abs_err):20.8f} | {abs_err[-1]:20.8f}")

    # Uji RK4 dengan h = 0.1 (sama dengan h awal Heun di jurnal)
    t_rk4, y_rk4 = rk4_method_from_scratch(sistem_osilator, [x0, v0], t0, tf, 0.1, m, k, b)
    x_e_rk4 = solusi_eksak_underdamped(t_rk4, m, k, b, x0, v0)
    abs_err_rk4 = np.abs(x_e_rk4 - y_rk4[:, 0])
    hasil_eksperimen["RK4 (h=0.1)"] = (t_rk4, y_rk4[:, 0], abs_err_rk4)
    print(f"{'RK4 (Orde 4)':<18} | {0.1:6.2f} | {np.max(abs_err_rk4):20.8f} | {abs_err_rk4[-1]:20.8f}")

    print("
Insight Eksperimen:")
    print("- Saat h diperkecil 10x (0.1 -> 0.01), galat Heun turun ~100x lipat (bukti O(h^2)).")
    print("- Dengan h yang sama (0.1), RK4 jauh lebih akurat dibanding Heun.")
    print("- Mengapa galat % di Tabel 1 jurnal terlihat melonjak besar di t=14..20?")
    print("  Karena saat osilasi meluruh mendekati 0, penyebut 'exact_values' pada rumus")
    print("  ((eksak - heun) / eksak) * 100 sangat kecil, sehingga selisih absolut yang kecil")
    print("  pun terlihat sebagai persentase yang sangat besar!")

    return hasil_eksperimen


# ==============================================================================
# VISUALISASI LENGKAP (TAHAP 1 s.d. TAHAP 4)
# ==============================================================================

def buat_visualisasi(t1, y1_eksak, y1_euler, y1_heun,
                     t_vals, x_heun, x_eksak, err_persen,
                     hasil_eksperimen):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Pembelajaran Bertahap: Metode Heun (RK2) untuk Osilator Harmonik Teredam",
                 fontsize=14, fontweight="bold")

    # Plot 1: Tahap 1 (Euler vs Heun pada PDB orde 1)
    ax1 = axes[0, 0]
    ax1.plot(t1, y1_eksak, "k-", linewidth=2, label="Solusi Eksak")
    ax1.plot(t1, y1_euler, "ro--", label="Euler (Orde 1)")
    ax1.plot(t1, y1_heun, "bs-.", label="Heun (RK2)")
    ax1.set_title("Tahap 1: PDB Orde 1 (dy/dt = -0.5y, h=1.0)")
    ax1.set_xlabel("Waktu (t)")
    ax1.set_ylabel("y(t)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Replikasi Gambar 5 Jurnal (Heun vs Eksak)
    ax2 = axes[0, 1]
    ax2.plot(t_vals, x_eksak, "navy", linewidth=1.8, label="Solusi Eksak")
    ax2.plot(t_vals, x_heun, "brown", linestyle="--", linewidth=1.5, label="Metode Heun (h=0.1)")
    ax2.set_title("Tahap 3: Replikasi Jurnal (Simpangan vs Waktu)")
    ax2.set_xlabel("Waktu (t) [s]")
    ax2.set_ylabel("Simpangan (x) [m]")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Replikasi Gambar 6 Jurnal (Galat Relatif % setiap 1 detik)
    ax3 = axes[1, 0]
    idx_detik = [i for i in range(len(t_vals))
                 if np.isclose(t_vals[i] % 1.0, 0.0) or np.isclose(t_vals[i] % 1.0, 1.0)]
    ax3.plot(t_vals[idx_detik], err_persen[idx_detik], "ro--", markersize=4, label="Galat Relatif (%)")
    ax3.set_title("Tahap 3: Galat Relatif Heun (%) per Detik")
    ax3.set_xlabel("Waktu (t) [s]")
    ax3.set_ylabel("Error (%)")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Tahap 4 (Perbandingan Galat Absolut: variasi h & RK4)
    ax4 = axes[1, 1]
    for label, (tv, _, abs_err) in hasil_eksperimen.items():
        ax4.plot(tv, abs_err, label=label, linewidth=1.4)
    ax4.set_title("Tahap 4: Eksperimen Galat Absolut (Skala Log)")
    ax4.set_xlabel("Waktu (t) [s]")
    ax4.set_ylabel("|Eksak - Numerik| [m]")
    ax4.set_yscale("log")
    ax4.legend()
    ax4.grid(True, which="both", alpha=0.3)

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    plt.savefig("visualisasi_heun_osilator.png", dpi=150)
    print("
Grafik berhasil disimpan ke: visualisasi_heun_osilator.png")
    plt.show()


# ==============================================================================
# EKSEKUSI UTAMA
# ==============================================================================

if __name__ == "__main__":
    # Jalankan Tahap 1
    t1, y1_eksak, y1_euler, y1_heun = tahap_1_euler_vs_heun_dasar()

    # Jalankan Tahap 2 & 3 (Replikasi Jurnal)
    t_vals, x_heun, x_eksak, err_persen, params = tahap_2_dan_3_replikasi_jurnal()

    # Jalankan Tahap 4 (Eksperimen)
    hasil_eksperimen = tahap_4_eksperimen(params)

    # Tampilkan Visualisasi
    buat_visualisasi(
        t1, y1_eksak, y1_euler, y1_heun,
        t_vals, x_heun, x_eksak, err_persen,
        hasil_eksperimen
    )
