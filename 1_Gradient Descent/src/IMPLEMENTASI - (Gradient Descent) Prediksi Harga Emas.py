"""Implementasi Utama: Prediksi Harga Emas Menggunakan Regresi Linear dan Gradient Descent.

Menjalankan seluruh alur pemodelan deret historis harga emas (28 Agustus 2025 -
30 Januari 2026): pemuatan dataset, verifikasi konversi USD/troy ounce ke
IDR/gram, pemeriksaan kebersihan data dan pencilan (IQR), transformasi tanggal
ke indeks hari numerik, normalisasi Z-score, pelatihan Regresi Linear dengan
Batch Gradient Descent, evaluasi MSE dan R^2, serta proyeksi harga masa depan.

RUMUS MATEMATIS:
- Konversi Mata Uang:
    Harga_{Rp/gram} = (Harga_{USD/oz} * Kurs_{USD/IDR}) / 31.1035
- Normalisasi Z-Score:
    x_norm = (x - x_bar) / sigma_x,   y_norm = (y - y_bar) / sigma_y
- Regresi Linear & MSE:
    y_hat_norm = w * x_norm + b
    MSE = (1 / n) * sum_{i=1}^n (y_i - y_hat_i)^2
- Gradien & Pembaruan Batch Gradient Descent:
    dMSE/dw = (2 / n) * sum_{i=1}^n (y_hat_norm,i - y_norm,i) * x_norm,i
    dMSE/db = (2 / n) * sum_{i=1}^n (y_hat_norm,i - y_norm,i)
    w <- w - alpha * dMSE/dw,   b <- b - alpha * dMSE/db
- Koefisien Determinasi:
    R^2 = 1 - sum(y_i - y_hat_i)^2 / sum(y_i - y_bar)^2
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "DATASET - (Gradient Descent) Harga Emas Historis.csv"
LIB_DIR = BASE_DIR / "lib"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

gd = importlib.import_module("LIBRARY - (Gradient Descent) Math Library")


def load_and_clean_dataset(csv_path: Path) -> pd.DataFrame:
    """Memuat dataset historis harga emas, memeriksa integritas, dan memvalidasi konversi."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {csv_path}")

    df = pd.read_csv(csv_path)
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    for col in ["Hari_ke", "Adj_Close_USD_oz", "Kurs_USD_IDR", "Harga_Rp_per_Gram"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_count = int(df[["Tanggal", "Hari_ke", "Harga_Rp_per_Gram"]].isna().sum().sum())
    dup_count = int(df.duplicated(subset=["Tanggal"]).sum())
    df = df.dropna(subset=["Tanggal", "Hari_ke", "Harga_Rp_per_Gram"]).drop_duplicates(subset=["Tanggal"])
    df = df.sort_values("Hari_ke").reset_index(drop=True)

    # Verifikasi rumus konversi: Harga_{Rp/gram} = (Adj_Close_USD * Kurs) / 31.1035
    converted = [
        gd.usd_oz_to_idr_gram(float(u), float(k))
        for u, k in zip(df["Adj_Close_USD_oz"], df["Kurs_USD_IDR"])
    ]
    max_conv_diff = max(abs(c - float(r)) for c, r in zip(converted, df["Harga_Rp_per_Gram"]))

    # Deteksi outlier IQR (dipertahankan karena fluktuasi tajam merupakan dinamika pasar nyata)
    iqr_info = gd.detect_iqr_outliers(df["Harga_Rp_per_Gram"].tolist())

    print("=== TAHAP 1 & 2: PEMUATAN, KONVERSI, DAN PEMBERSIHAN DATA ===")
    print(f"Jumlah observasi valid   : {len(df)} baris ({df['Tanggal'].min().date()} s.d. {df['Tanggal'].max().date()})")
    print(f"Missing values / Duplikat: {missing_count} / {dup_count}")
    print(f"Selisih maks konversi IDR: Rp {max_conv_diff:.2f}/gram")
    print(
        f"Batas IQR Harga (Rp/g)   : [{iqr_info['lower_bound']:,.0f}, {iqr_info['upper_bound']:,.0f}] | "
        f"Outlier terdeteksi: {len(iqr_info['outlier_indices'])} titik (dipertahankan)"
    )
    return df


def run_gold_prediction_pipeline(df: pd.DataFrame) -> Dict[str, object]:
    """Menjalankan normalisasi Z-score, pelatihan Batch GD, evaluasi 80/20 & penuh, serta proyeksi."""
    x_all = df["Hari_ke"].astype(float).tolist()
    y_all = df["Harga_Rp_per_Gram"].astype(float).tolist()

    # Tahap 3: Normalisasi Z-score penuh (mengikuti formulasi standar Z-score)
    x_mean, x_std = gd.zscore_fit(x_all)
    y_mean, y_std = gd.zscore_fit(y_all)
    x_norm = gd.zscore_transform(x_all, x_mean, x_std)
    y_norm = gd.zscore_transform(y_all, y_mean, y_std)

    # Tahap 4: Pelatihan Regresi Linear dengan Batch Gradient Descent (alpha=0.05, 1000 epoch)
    w_full, b_full, loss_hist = gd.train_linear_regression_gd(
        x_norm, y_norm, learning_rate=0.05, epochs=1000, w_init=0.0, b_init=0.0
    )

    # Tahap 5A: Evaluasi pada seluruh data (skala asli Rupiah/gram)
    y_pred_norm_all = gd.predict_linear_1d(x_norm, w_full, b_full)
    y_pred_idr_all = gd.zscore_inverse(y_pred_norm_all, y_mean, y_std)
    mse_full = gd.mean_squared_error(y_all, y_pred_idr_all)
    rmse_full = gd.root_mean_squared_error(y_all, y_pred_idr_all)
    mae_full = gd.mean_absolute_error(y_all, y_pred_idr_all)
    r2_full = gd.r2_score_manual(y_all, y_pred_idr_all)

    # Tahap 5B: Evaluasi pembandingan pembagian data 80% Latih / 20% Uji (acak terstruktur, seed=42)
    shuffled_idx = df.sample(frac=1.0, random_state=42).index.tolist()
    n_train = int(0.8 * len(df))
    train_idx = sorted(shuffled_idx[:n_train])
    test_idx = sorted(shuffled_idx[n_train:])

    x_tr_raw = [x_all[i] for i in train_idx]
    y_tr_raw = [y_all[i] for i in train_idx]
    x_te_raw = [x_all[i] for i in test_idx]
    y_te_raw = [y_all[i] for i in test_idx]

    mx_tr, sx_tr = gd.zscore_fit(x_tr_raw)
    my_tr, sy_tr = gd.zscore_fit(y_tr_raw)
    w_split, b_split, _ = gd.train_linear_regression_gd(
        gd.zscore_transform(x_tr_raw, mx_tr, sx_tr),
        gd.zscore_transform(y_tr_raw, my_tr, sy_tr),
        learning_rate=0.05,
        epochs=1000,
    )
    y_te_pred_norm = gd.predict_linear_1d(gd.zscore_transform(x_te_raw, mx_tr, sx_tr), w_split, b_split)
    y_te_pred_idr = gd.zscore_inverse(y_te_pred_norm, my_tr, sy_tr)
    mse_test = gd.mean_squared_error(y_te_raw, y_te_pred_idr)
    rmse_test = gd.root_mean_squared_error(y_te_raw, y_te_pred_idr)
    r2_test = gd.r2_score_manual(y_te_raw, y_te_pred_idr)

    # Tahap 6: Proyeksi harga emas masa depan (Feb 2026 - Mei 2027)
    base_date = pd.Timestamp("2025-08-28")
    target_dates = [
        "2026-02-15",
        "2026-03-01",
        "2026-04-01",
        "2026-05-01",
        "2026-05-07",
        "2027-05-07",
    ]
    future_rows: List[Dict[str, object]] = []
    for dt_str in target_dates:
        dt = pd.Timestamp(dt_str)
        day_idx = float((dt - base_date).days)
        x_f_norm = gd.zscore_transform([day_idx], x_mean, x_std)
        y_f_norm = gd.predict_linear_1d(x_f_norm, w_full, b_full)
        y_f_idr = gd.zscore_inverse(y_f_norm, y_mean, y_std)[0]
        future_rows.append(
            {
                "Tanggal": dt_str,
                "Hari_ke": int(day_idx),
                "Z_Score_Hari": round(x_f_norm[0], 6),
                "Prediksi_Harga_Rp_per_Gram": round(y_f_idr),
            }
        )

    print("\n=== TAHAP 3 & 4: NORMALISASI Z-SCORE & PELATIHAN GRADIENT DESCENT ===")
    print(f"Statistik X (Hari_ke)    : mean = {x_mean:.4f}, std = {x_std:.4f}")
    print(f"Statistik Y (Harga Rp/g) : mean = {y_mean:,.2f}, std = {y_std:,.2f}")
    print(f"Bobot (w) ternormalisasi : {w_full:.12f}")
    print(f"Bias  (b) ternormalisasi : {b_full:.4e}")
    print(f"MSE akhir (skala Z-score): {loss_hist[-1]:.6f}")

    print("\n=== TAHAP 5: EVALUASI KINERJA MODEL ===")
    print(f"[Model Utama - Seluruh Data] MSE = {mse_full:,.2f} | RMSE = Rp {rmse_full:,.2f} | MAE = Rp {mae_full:,.2f} | R^2 = {r2_full:.6f}")
    print(f"[Validasi 80/20 - Data Uji ] MSE = {mse_test:,.2f} | RMSE = Rp {rmse_test:,.2f} | R^2 = {r2_test:.6f}")

    print("\n=== TAHAP 6: PROYEKSI HARGA EMAS MASA DEPAN ===")
    for row in future_rows:
        print(f"  {row['Tanggal']} (Hari ke-{row['Hari_ke']:>3d}) -> Rp {row['Prediksi_Harga_Rp_per_Gram']:>10,d} / gram")

    # Simpan laporan CSV
    eval_df = pd.DataFrame(
        [
            {"Skenario": "Full_Dataset_Trend", "w_norm": w_full, "b_norm": b_full, "MSE": mse_full, "RMSE": rmse_full, "MAE": mae_full, "R2": r2_full},
            {"Skenario": "Split_80_20_Test", "w_norm": w_split, "b_norm": b_split, "MSE": mse_test, "RMSE": rmse_test, "MAE": gd.mean_absolute_error(y_te_raw, y_te_pred_idr), "R2": r2_test},
        ]
    )
    eval_df.to_csv(OUT_DIR / "LAPORAN - (Gradient Descent) Ringkasan Evaluasi Model.csv", index=False)
    future_df = pd.DataFrame(future_rows)
    future_df.to_csv(OUT_DIR / "LAPORAN - (Gradient Descent) Prediksi Harga Emas Masa Depan.csv", index=False)

    return {
        "loss_hist": loss_hist,
        "y_pred_idr_all": y_pred_idr_all,
        "test_dates": df.iloc[test_idx]["Tanggal"].tolist(),
        "test_days": x_te_raw,
        "y_te_raw": y_te_raw,
        "y_te_pred_idr": y_te_pred_idr,
        "future_df": future_df,
        "w_full": w_full,
        "r2_full": r2_full,
    }


def save_visualizations(df: pd.DataFrame, res: Dict[str, object]) -> None:
    """Menyimpan 5 grafik terpisah (1 grafik = 1 PNG, 200 DPI) di folder visualisasi."""
    plt.rcParams.update({"font.size": 10.5})

    # 1. Tren Historis Harga Emas
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(df["Tanggal"], df["Harga_Rp_per_Gram"], color="#1f77b4", linewidth=2.0, label="Harga Aktual (Rp/gram)")
    ax.set_title("Tren Historis Harga Emas Harian (Agu 2025 – Jan 2026)", fontweight="bold")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Harga Emas (Rp/gram)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Tren Historis Harga Emas.png", dpi=200)
    plt.close(fig)

    # 2. Konvergensi MSE Gradient Descent
    loss_hist = res["loss_hist"]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(range(1, len(loss_hist) + 1), loss_hist, color="#d62728", linewidth=2.2, label="MSE Ternormalisasi")
    ax.set_title("Konvergensi Fungsi Biaya MSE selama Pelatihan Gradient Descent", fontweight="bold")
    ax.set_xlabel("Iterasi (Epoch)")
    ax.set_ylabel("Mean Squared Error (Skala Z-Score)")
    ax.set_xlim(0, 200)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Konvergensi MSE Gradient Descent.png", dpi=200)
    plt.close(fig)

    # 3. Garis Regresi Linear vs Data Historis
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.scatter(df["Hari_ke"], df["Harga_Rp_per_Gram"], color="#1f77b4", s=34, alpha=0.85, label="Data Historis")
    ax.plot(
        df["Hari_ke"],
        res["y_pred_idr_all"],
        color="#d62728",
        linewidth=2.4,
        label=f"Garis Regresi GD (w={res['w_full']:.4f}, R²={res['r2_full']:.4f})",
    )
    ax.set_title("Prediksi Tren Harga Emas: Regresi Linear dengan Gradient Descent", fontweight="bold")
    ax.set_xlabel("Indeks Waktu (Hari ke-n sejak 28 Agu 2025)")
    ax.set_ylabel("Harga Emas (Rp/gram)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Garis Regresi Linear Harga Emas.png", dpi=200)
    plt.close(fig)

    # 4. Evaluasi Data Uji 80/20
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(res["test_days"], res["y_te_raw"], "o-", color="#2b6cb0", linewidth=1.6, label="Harga Aktual Data Uji (20%)")
    ax.plot(res["test_days"], res["y_te_pred_idr"], "s--", color="#dd6b20", linewidth=2.0, label="Prediksi Model Regresi Linear")
    ax.set_title("Evaluasi Prediksi vs Aktual pada Data Uji (Split 80/20)", fontweight="bold")
    ax.set_xlabel("Indeks Waktu (Hari ke-n)")
    ax.set_ylabel("Harga Emas (Rp/gram)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Evaluasi Prediksi vs Aktual Data Uji.png", dpi=200)
    plt.close(fig)

    # 5. Proyeksi Harga Emas Masa Depan
    fdf = res["future_df"]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.scatter(df["Hari_ke"], df["Harga_Rp_per_Gram"], color="#718096", s=26, alpha=0.65, label="Data Historis (Agu 2025 – Jan 2026)")
    ax.plot(df["Hari_ke"], res["y_pred_idr_all"], color="#1f77b4", linewidth=2.0, label="Tren Regresi Linear")
    ax.scatter(fdf["Hari_ke"], fdf["Prediksi_Harga_Rp_per_Gram"], color="#2ca02c", s=65, zorder=5, label="Proyeksi (Feb 2026 – Mei 2027)")
    ax.plot(
        [df["Hari_ke"].iloc[-1], fdf["Hari_ke"].iloc[-1]],
        [res["y_pred_idr_all"][-1], fdf["Prediksi_Harga_Rp_per_Gram"].iloc[-1]],
        "--",
        color="#2ca02c",
        linewidth=1.5,
    )
    ax.set_title("Proyeksi Tren Harga Emas Jangka Menengah dengan Regresi Linear GD", fontweight="bold")
    ax.set_xlabel("Indeks Waktu (Hari ke-n sejak 28 Agu 2025)")
    ax.set_ylabel("Harga Emas (Rp/gram)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Gradient Descent) Proyeksi Harga Emas Masa Depan.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Fungsi utama untuk mengeksekusi keseluruhan alur prediksi harga emas."""
    df = load_and_clean_dataset(DATA_PATH)
    res = run_gold_prediction_pipeline(df)
    save_visualizations(df, res)
    print(f"\nLaporan CSV tersimpan di: {OUT_DIR}")
    print(f"Visualisasi PNG tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
