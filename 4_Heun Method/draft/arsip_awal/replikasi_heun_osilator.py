"""
Replikasi Penelitian Jurnal:
"IMPLEMENTASI RUNGE-KUTTA ORDE 2 DENGAN METODE HEUN UNTUK ANALISIS OSILATOR HARMONIK TEREDAM"
Penulis: Anastasya Putri Wibowo, Elizabeth Hutasoit, Niquita Sepha Kanaya,
         Anggi Pasha Aritonang, Yulita Molliq Rangkuti
Jurnal: MATHunesa (Jurnal Ilmiah Matematika), Vol. 13 No. 02, Tahun 2025, hal. 450-457.

Catatan Penting Replikasi:
- Pada bagian METODE (teks hal. 452), disebutkan massa m = 5 kg.
- Namun pada bagian HASIL DAN PEMBAHASAN (Gambar 3 hal. 454 & Tabel 1 hal. 455),
  kode asli penulis menggunakan m = 1.5 kg.
- Replikasi ini menggunakan m = 1.5 kg sesuai kode asli (Gambar 3) dan Tabel 1 jurnal
  untuk memastikan hasil numerik cocok dengan yang dilaporkan dalam jurnal.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==============================================================================
# 1. KONFIGURASI PARAMETER SISTEM & SIMULASI (Sesuai Gambar 3 & 4 Jurnal)
# ==============================================================================
class OscillatorConfig:
    m: float = 1.5      # Massa (kg) -> sesuai Gambar 3 & Tabel 1 jurnal
    k: float = 26.8     # Konstanta pegas (N/m)
    b: float = 0.9      # Koefisien redaman (Ns/m)

    # Kondisi awal (t = 0)
    x0: float = 0.56    # Simpangan awal (m)
    v0: float = 10.0    # Kecepatan awal (m/s)

    # Pengaturan waktu simulasi
    t0: float = 0.0     # Waktu awal (s)
    tf: float = 20.0    # Waktu akhir (s)
    h: float = 0.1      # Langkah waktu (s)


# ==============================================================================
# 2. DATA HASIL JURNAL (Tabel 1, hal. 455) UNTUK PERBANDINGAN
# ==============================================================================
JOURNAL_TABLE_1 = {
    "t": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
          11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0],
    "x_heun_jurnal": [
        0.560000, -1.841780, 0.681339, 0.670668, -0.747821, 0.026413,
        0.407830, -0.235778, -0.102524, 0.188618, -0.044276, -0.082494,
        0.069669, 0.008836, -0.441130, 0.018902, 0.014664, -0.018612,
        0.001802, 0.009530, -0.006178
    ],
    "x_exact_jurnal": [
        0.560000, -1.768646, 0.940134, 0.307555, -0.732882, 0.348129,
        0.156670, -0.301561, 0.126716, 0.076125, -0.123235, 0.045143,
        0.035793, 0.050020, 0.015637, 0.016423, -0.020165, 0.005210,
        0.007392, -0.008073, 0.001637
    ],
    "error_pct_jurnal": [
        0.000000, -4.135050, 27.527384, -118.064519, -2.038313, 92.412756,
        -160.311176, 21.813970, 180.909077, -147.775241, 64.072006,
        282.739439, -94.646592, 117.664515, 382.102591, -15.099902,
        172.720327, 457.231595, 75.624299, 218.049215, 477.354123
    ],
}


# ==============================================================================
# 3. MODEL FISIS & SOLVER NUMERIK (Sesuai Gambar 3 Jurnal)
# ==============================================================================
def damped_oscillator_ode(t: float, y: np.ndarray, m: float, k: float, b: float) -> np.ndarray:
    """
    Sistem persamaan diferensial biasa (PDB) orde 1 hasil reduksi dari:
        m * x'' + b * x' + k * x = 0
    dengan y = [x, v], dimana v = dx/dt.
    """
    dxdt = y[1]
    dvdt = -(b / m) * y[1] - (k / m) * y[0]
    return np.array([dxdt, dvdt], dtype=float)


def heun_method(f, y0: list, t0: float, tf: float, h: float, *args) -> tuple[np.ndarray, np.ndarray]:
    """
    Metode Heun (Runge-Kutta Orde 2 / Prediktor-Korektor):
        k1 = f(t_i, y_i)
        y_pred = y_i + h * k1
        k2 = f(t_i + h, y_pred)
        y_{i+1} = y_i + (h / 2) * (k1 + k2)
    """
    t_values = np.arange(t0, tf + h, h)
    y_values = [np.array(y0, dtype=float)]
    y = np.array(y0, dtype=float)

    for t in t_values[:-1]:
        k1 = f(t, y, *args)
        y_pred = y + h * k1
        k2 = f(t + h, y_pred, *args)

        y = y + (h / 2.0) * (k1 + k2)
        y_values.append(y.copy())

    return t_values, np.array(y_values)


def exact_solution(t: float | np.ndarray, x0: float, v0: float, m: float, k: float, b: float):
    """
    Solusi analitik (eksak) untuk sistem osilator harmonik teredam ringan (underdamped):
        b^2 - 4*k*m < 0
    """
    discriminant = b**2 - 4 * k * m
    if discriminant >= 0:
        raise ValueError(f"Sistem bukan underdamped (b^2 - 4km = {discriminant:.4f} >= 0).")

    omega_d = np.sqrt(k / m - (b / (2 * m))**2)
    A = x0
    B = (v0 + (b / (2 * m)) * x0) / omega_d
    return np.exp(-b * t / (2 * m)) * (A * np.cos(omega_d * t) + B * np.sin(omega_d * t))


def compute_relative_error_pct(exact: np.ndarray, approx: np.ndarray) -> np.ndarray:
    """
    Galat relatif berpersen sesuai rumus Gambar 4 jurnal:
        error_heun = ((exact_values - y_values[:, 0]) / exact_values) * 100
    """
    return ((exact - approx) / exact) * 100.0


# ==============================================================================
# 4. EVALUASI & PERBANDINGAN DENGAN JURNAL
# ==============================================================================
def run_replication(config: OscillatorConfig = OscillatorConfig()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menjalankan simulasi lengkap, memfilter per detik, dan membandingkan dengan jurnal."""
    # Cek jenis redaman
    disc = config.b**2 - 4 * config.k * config.m
    print(f"Parameter Sistem: m={config.m} kg, k={config.k} N/m, b={config.b} Ns/m")
    print(f"Diskriminan (b^2 - 4km) = {disc:.4f} -> Underdamped (teredam ringan)")
    print(f"Kondisi Awal: x0={config.x0} m, v0={config.v0} m/s | t=[{config.t0}, {config.tf}], h={config.h}")

    # 1. Jalankan metode Heun
    t_values, y_values = heun_method(
        damped_oscillator_ode,
        [config.x0, config.v0],
        config.t0,
        config.tf,
        config.h,
        config.m,
        config.k,
        config.b,
    )

    # 2. Hitung solusi eksak
    exact_values = exact_solution(t_values, config.x0, config.v0, config.m, config.k, config.b)

    # 3. Hitung galat relatif (%)
    error_heun = compute_relative_error_pct(exact_values, y_values[:, 0])

    # Data penuh (setiap h = 0.1 s)
    df_full = pd.DataFrame({
        "t": t_values,
        "x_heun": y_values[:, 0],
        "v_heun": y_values[:, 1],
        "x_exact": exact_values,
        "error_pct": error_heun,
        "abs_error": np.abs(exact_values - y_values[:, 0]),
    })

    # 4. Filter hanya nilai setiap detik (0, 1, 2, ..., 20) sesuai Gambar 4
    filtered_indices = [i for i in range(len(t_values)) if np.isclose(t_values[i] % 1.0, 0.0, atol=1e-9)]
    df_sec = df_full.iloc[filtered_indices].reset_index(drop=True)

    # Gabungkan dengan Tabel 1 Jurnal
    df_jurnal = pd.DataFrame(JOURNAL_TABLE_1)
    df_compare = df_sec[["t", "x_heun", "x_exact", "error_pct", "abs_error"]].merge(
        df_jurnal, on="t", how="left"
    )
    df_compare["diff_heun_vs_jurnal"] = np.abs(df_compare["x_heun"] - df_compare["x_heun_jurnal"])
    df_compare["diff_exact_vs_jurnal"] = np.abs(df_compare["x_exact"] - df_compare["x_exact_jurnal"])

    return df_full, df_compare


# ==============================================================================
# 5. VISUALISASI (Sesuai Gambar 5 & Gambar 6 Jurnal)
# ==============================================================================
def plot_results(df_full: pd.DataFrame, df_compare: pd.DataFrame, save_prefix: str = "replikasi_heun"):
    """Membuat ulang grafik Gambar 5 dan Gambar 6 dari jurnal."""
    # Gambar 5: Perbandingan Simpangan Heun dan Eksak
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(df_full["t"], df_full["x_heun"], linestyle="--", color="#7B3F61", label="Metode Heun", linewidth=1.5)
    ax1.plot(df_full["t"], df_full["x_exact"], linestyle="-", color="#000080", label="Solusi Eksak", linewidth=1.5)
    ax1.set_title("Perbandingan Simpangan Heun dan Eksak")
    ax1.set_xlabel("Waktu (t)")
    ax1.set_ylabel("Simpangan (x)")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper right")
    plt.tight_layout()
    fig1.savefig(f"{save_prefix}_simpangan.png", dpi=150)

    # Gambar 6: Galat Metode Heun terhadap Waktu
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.plot(df_compare["t"], df_compare["error_pct"], marker="o", linestyle="--", color="#A30000", label="Error Heun (%)")
    ax2.set_title("Galat Metode Heun terhadap Waktu")
    ax2.set_xlabel("Waktu (t)")
    ax2.set_ylabel("Error Heun (%)")
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="upper left")
    plt.tight_layout()
    fig2.savefig(f"{save_prefix}_galat.png", dpi=150)

    plt.close("all")


def main():
    config = OscillatorConfig()
    df_full, df_compare = run_replication(config)

    # Tampilkan Tabel Perbandingan
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print("=== TABEL HASIL REPLIKASI vs TABEL 1 JURNAL ===")
    print(df_compare[["t", "x_heun", "x_heun_jurnal", "x_exact", "x_exact_jurnal", "error_pct", "error_pct_jurnal"]].to_string(index=False))

    # Ringkasan Metrik Evaluasi
    mae_full = np.mean(df_full["abs_error"])
    rmse_full = np.sqrt(np.mean(df_full["abs_error"] ** 2))
    max_abs_err = np.max(df_full["abs_error"])
    max_rel_err = np.max(np.abs(df_compare["error_pct"]))

    print("=== RINGKASAN METRIK EVALUASI (t = 0..20 s, h = 0.1 s) ===")
    print(f"MAE  (Mean Absolute Error) : {mae_full:.6f} m")
    print(f"RMSE (Root Mean Sq Error)  : {rmse_full:.6f} m")
    print(f"Max Absolute Error         : {max_abs_err:.6f} m")
    print(f"Max |Relative Error| (per s): {max_rel_err:.2f} %")

    # Cek titik yang berbeda jauh akibat typo di jurnal
    print("=== DETEKSI PERBEDAAN / TYPO PADA TABEL 1 JURNAL ===")
    outliers = df_compare[(df_compare["diff_heun_vs_jurnal"] > 1e-3) | (df_compare["diff_exact_vs_jurnal"] > 1e-3)]
    if not outliers.empty:
        print(outliers[["t", "x_heun", "x_heun_jurnal", "x_exact", "x_exact_jurnal", "error_pct", "error_pct_jurnal"]].to_string(index=False))
    else:
        print("Seluruh nilai identik dalam batas toleransi 1e-3.")

    # Simpan CSV & Grafik
    df_compare.to_csv("replikasi_perbandingan_jurnal.csv", index=False)
    plot_results(df_full, df_compare)
    print("File output tersimpan:")
    print("- replikasi_perbandingan_jurnal.csv")
    print("- replikasi_heun_simpangan.png")
    print("- replikasi_heun_galat.png")


if __name__ == "__main__":
    main()
