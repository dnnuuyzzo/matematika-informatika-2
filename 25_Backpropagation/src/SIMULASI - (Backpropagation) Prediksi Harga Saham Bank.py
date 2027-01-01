import csv
import importlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Backpropagation) Math Library")


def generate_stock_series(start_price, end_price, n_rows=1200, seed=42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 10.0, n_rows)
    trend = start_price + (end_price - start_price) * (t / 10.0)
    trend += 140.0 * np.sin(t * 1.4) + np.cumsum(rng.normal(0.0, 9.0, n_rows))
    open_p = trend + rng.normal(0.0, 12.0, n_rows)
    close_p = open_p + rng.normal(1.5, 18.0, n_rows)
    high_p = np.maximum(open_p, close_p) + np.abs(rng.normal(15.0, 8.0, n_rows))
    low_p = np.minimum(open_p, close_p) - np.abs(rng.normal(15.0, 8.0, n_rows))
    volume = np.abs(rng.normal(75_000_000, 12_000_000, n_rows))

    df = pd.DataFrame({
        "Open": open_p,
        "High": high_p,
        "Low": low_p,
        "Close": close_p,
        "Volume": volume,
    })
    df["MA_5"] = df["Close"].rolling(5).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["Target"] = df["Close"].shift(-1)
    return df.dropna().reset_index(drop=True)


def plot_prediksi(y_true, y_pred, bank_name, rmse, path):
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=150)
    ax.plot(y_true, label="Aktual", color="#1D4ED8", lw=1.8)
    ax.plot(y_pred, label="Prediksi BPNN", color="#DC2626", lw=1.5, linestyle="--")
    ax.set_xlabel("Hari Uji")
    ax.set_ylabel("Harga Penutupan (IDR)")
    ax.set_title(f"Prediksi Harga Saham {bank_name} (RMSE = {rmse:.2f})", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_residual(y_true, y_pred, bank_name, path):
    res = np.asarray(y_true).ravel() - np.asarray(y_pred).ravel()
    fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=150)
    ax.plot(res, color="#7C3AED", lw=1.2)
    ax.axhline(0.0, color="#111827", linestyle="--", lw=1.0)
    ax.set_xlabel("Hari Uji")
    ax.set_ylabel("Residual (Aktual - Prediksi)")
    ax.set_title(f"Distribusi Residual Prediksi Saham {bank_name}", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss_history(losses, bank_name, path):
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=150)
    ax.semilogy(range(1, len(losses) + 1), losses, color="#059669", lw=2.0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (Skala Log)")
    ax.set_title(f"Kurva Konvergensi Training BPNN - {bank_name}", fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_eksperimen_neuron(neuron_list, rmse_list, path):
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=150)
    ax.plot(neuron_list, rmse_list, "o-", color="#EA580C", lw=2.2, markersize=7)
    for n, r in zip(neuron_list, rmse_list):
        ax.annotate(f"{r:.1f}", xy=(n, r), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Jumlah Neuron Hidden Layer")
    ax.set_ylabel("RMSE Uji (IDR)")
    ax.set_title("Pengaruh Jumlah Neuron Hidden Layer terhadap RMSE (BBCA)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    banks = [
        ("BMRI", "Bank Mandiri", 1975.0, 6150.0, 6, 42),
        ("BBRI", "Bank BRI", 1427.0, 4400.0, 10, 43),
        ("BBCA", "Bank BCA", 1750.0, 10150.0, 8, 44),
    ]
    feature_cols = ["Open", "High", "Low", "Volume", "MA_5", "MA_20"]
    ringkasan = []

    for kode, nama, p_start, p_end, hidden, seed in banks:
        df = generate_stock_series(p_start, p_end, n_rows=1200, seed=seed)
        X = df[feature_cols].values
        y = df["Target"].values.reshape(-1, 1)
        split = int(0.85 * len(df))

        sx, sy = math_lib.MinMaxScalerManual(), math_lib.MinMaxScalerManual()
        X_train = sx.fit_transform(X[:split])
        X_test = sx.transform(X[split:])
        y_train = sy.fit_transform(y[:split])
        y_test_raw = y[split:].ravel()

        model = math_lib.SimpleBPNN(n_input=len(feature_cols), n_hidden=hidden, learning_rate=0.05, seed=seed)
        model.fit(X_train, y_train, epochs=350)
        y_pred = sy.inverse_transform(model.predict(X_test)).ravel()

        rmse = math_lib.hitung_rmse(y_test_raw, y_pred)
        mae = math_lib.hitung_mae(y_test_raw, y_pred)
        mape = math_lib.hitung_mape(y_test_raw, y_pred)
        da = math_lib.hitung_directional_accuracy(y_test_raw, y_pred)

        plot_prediksi(y_test_raw, y_pred, nama, rmse, VIS_DIR / f"VISUALISASI - (Backpropagation) Prediksi Saham {kode}.png")
        plot_residual(y_test_raw, y_pred, nama, VIS_DIR / f"VISUALISASI - (Backpropagation) Residual Saham {kode}.png")
        plot_loss_history(model.loss_history, nama, VIS_DIR / f"VISUALISASI - (Backpropagation) Kurva Loss {kode}.png")

        ringkasan.append({"kode": kode, "nama": nama, "hidden": hidden, "rmse": rmse, "mae": mae, "mape": mape, "da": da})

        if kode == "BBCA":
            neuron_list = [3, 6, 9, 12, 16]
            rmse_neurons = []
            for nh in neuron_list:
                m_exp = math_lib.SimpleBPNN(n_input=len(feature_cols), n_hidden=nh, learning_rate=0.05, seed=seed)
                m_exp.fit(X_train, y_train, epochs=300)
                pred_exp = sy.inverse_transform(m_exp.predict(X_test)).ravel()
                rmse_neurons.append(math_lib.hitung_rmse(y_test_raw, pred_exp))
            plot_eksperimen_neuron(neuron_list, rmse_neurons, VIS_DIR / "VISUALISASI - (Backpropagation) Eksperimen Jumlah Neuron.png")

    csv_path = OUT_DIR / "DATA - (Backpropagation) Evaluasi Prediksi Saham Bank.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Ticker", "Bank", "Hidden Neuron", "RMSE", "MAE", "MAPE (%)", "Directional Accuracy (%)"])
        for r in ringkasan:
            writer.writerow([r["kode"], r["nama"], r["hidden"], f"{r['rmse']:.3f}", f"{r['mae']:.3f}", f"{r['mape']:.3f}", f"{r['da']:.2f}"])

    print("SIMULASI BACKPROPAGATION PREDIKSI SAHAM BANK")
    for r in ringkasan:
        print(f"{r['kode']} | RMSE={r['rmse']:.2f} | MAE={r['mae']:.2f} | MAPE={r['mape']:.2f}% | DA={r['da']:.1f}%")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
