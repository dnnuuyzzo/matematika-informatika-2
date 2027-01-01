import importlib
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

svm_lib = importlib.import_module("LIBRARY - (Support Vector Machine) Math Library")


def generate_transaction_dataset(n_samples: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_rows = [
        {"ID_Trans": "001", "Jumlah_Trans": 240000, "Rata_rata_Trans": 225000, "Kesalahan_Verifikasi_PIN": 0, "Ket": 1},
        {"ID_Trans": "002", "Jumlah_Trans": 1200000, "Rata_rata_Trans": 50000, "Kesalahan_Verifikasi_PIN": 0, "Ket": -1},
        {"ID_Trans": "003", "Jumlah_Trans": 45000, "Rata_rata_Trans": 70000, "Kesalahan_Verifikasi_PIN": 1, "Ket": 1},
        {"ID_Trans": "004", "Jumlah_Trans": 35000, "Rata_rata_Trans": 50000, "Kesalahan_Verifikasi_PIN": 3, "Ket": -1},
        {"ID_Trans": "005", "Jumlah_Trans": 30000, "Rata_rata_Trans": 150000, "Kesalahan_Verifikasi_PIN": 2, "Ket": 1},
    ]
    n_rem = max(0, n_samples - len(base_rows))
    n_norm = int(n_rem * 0.6)
    rows = list(base_rows)
    cid = 6

    for _ in range(n_norm):
        avg = int(rng.choice([50000, 70000, 100000, 130000, 150000, 200000, 225000]))
        rows.append({"ID_Trans": f"{cid:03d}", "Jumlah_Trans": int(np.clip(avg * rng.uniform(0.2, 1.5), 10000, 500000)),
                     "Rata_rata_Trans": avg, "Kesalahan_Verifikasi_PIN": int(rng.choice([0, 1, 2], p=[0.6, 0.25, 0.15])), "Ket": 1})
        cid += 1
    for i in range(n_rem - n_norm):
        avg = int(rng.choice([25000, 50000, 70000, 100000, 150000]))
        amt = int(rng.uniform(4.0, 20.0) * avg) if i % 2 == 0 else int(np.clip(avg * rng.uniform(0.3, 1.2), 15000, 250000))
        pin = int(rng.choice([0, 1, 2, 3], p=[0.4, 0.3, 0.1, 0.2])) if i % 2 == 0 else int(rng.choice([3, 4, 5], p=[0.6, 0.25, 0.15]))
        rows.append({"ID_Trans": f"{cid:03d}", "Jumlah_Trans": amt, "Rata_rata_Trans": avg, "Kesalahan_Verifikasi_PIN": pin, "Ket": -1})
        cid += 1
    return pd.DataFrame(rows)


def main() -> None:
    print("IMPLEMENTASI DETEKSI ANOMALI TRANSAKSI KEUANGAN (SVM RBF)")
    df = generate_transaction_dataset(100, seed=42)
    X = df[["Jumlah_Trans", "Rata_rata_Trans", "Kesalahan_Verifikasi_PIN"]].values.astype(float)
    y = df["Ket"].values

    scaler = svm_lib.ManualStandardScaler()
    Xs = scaler.fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(Xs, y, test_size=0.2, random_state=42, stratify=y)

    model = svm_lib.ManualScratchKernelSVM(C=1.0, gamma=0.3, epochs=500, seed=42).fit(X_tr, y_tr)
    with (OUT_DIR / "MODEL - (Support Vector Machine) Deteksi Anomali.pkl").open("wb") as f:
        pickle.dump(model, f)
    with (OUT_DIR / "SCALER - (Support Vector Machine) StandardScaler.pkl").open("wb") as f:
        pickle.dump(scaler, f)

    y_pred = model.predict(X_te)
    m_anom = svm_lib.hitung_metrik_klasifikasi(y_te, y_pred, target_class=-1)
    m_norm = svm_lib.hitung_metrik_klasifikasi(y_te, y_pred, target_class=1)
    acc = m_anom["accuracy"] * 100.0
    print(f"Akurasi={acc:.1f}% | F1 Anomali={m_anom['f1']*100:.1f}% | F1 Normal={m_norm['f1']*100:.1f}%")

    labels = ["Precision", "Recall", "F1-Score"]
    x = np.arange(len(labels))
    w = 0.35
    anom_vals = [m_anom["precision"] * 100, m_anom["recall"] * 100, m_anom["f1"] * 100]
    norm_vals = [m_norm["precision"] * 100, m_norm["recall"] * 100, m_norm["f1"] * 100]

    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w / 2, anom_vals, w, label="Anomali (-1)", color="#1f77b4")
    b2 = ax.bar(x + w / 2, norm_vals, w, label="Normal (1)", color="#ff7f0e")
    ax.axhline(acc, color="red", linestyle="--", label=f"Akurasi: {acc:.1f}%")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Skor (%)")
    ax.set_title("Evaluasi Deteksi Anomali Transaksi Keuangan (SVM RBF)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Support Vector Machine) Evaluasi Deteksi Anomali.png", dpi=150)
    plt.close(fig)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
