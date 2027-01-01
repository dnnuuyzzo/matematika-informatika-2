import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

svm_lib = importlib.import_module("LIBRARY - (Support Vector Machine) Math Library")


def generate_dataset(n_samples: int = 500, anomaly_ratio: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_anom = int(n_samples * anomaly_ratio)
    n_norm = n_samples - n_anom
    X_norm = np.vstack([
        np.column_stack([rng.normal(1.0, 0.35, n_norm // 2), rng.normal(50000, 10000, n_norm // 2), np.clip(rng.normal(0.5, 0.5, n_norm // 2), 0, 4)]),
        np.column_stack([rng.normal(0.4, 0.2, n_norm - n_norm // 2), rng.normal(60000, 10000, n_norm - n_norm // 2), np.clip(rng.normal(1.0, 0.4, n_norm - n_norm // 2), 0, 4)]),
    ])
    X_anom = np.vstack([
        np.column_stack([rng.normal(4.5, 1.0, n_anom // 2), rng.normal(40000, 10000, n_anom // 2), np.clip(rng.normal(1.5, 1.0, n_anom // 2), 0, 6)]),
        np.column_stack([rng.normal(1.3, 0.6, n_anom - n_anom // 2), rng.normal(50000, 10000, n_anom - n_anom // 2), np.clip(rng.normal(4.2, 0.8, n_anom - n_anom // 2), 2, 7)]),
    ])
    X = np.vstack([X_norm, X_anom])
    y = np.concatenate([np.ones(len(X_norm), dtype=int), -np.ones(len(X_anom), dtype=int)])
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def main() -> None:
    print("EKSPERIMEN SWEEP HYPERPARAMETER, KERNEL, DAN SCALING (SVM)")
    X, y = generate_dataset(500, 0.2, seed=42)
    X_sc = svm_lib.ManualStandardScaler().fit_transform(X)

    C_vals, g_vals = [0.1, 1.0, 10.0], [0.05, 0.3, 1.0]
    f1_mat = np.zeros((len(C_vals), len(g_vals)))
    for i, c in enumerate(C_vals):
        for j, g in enumerate(g_vals):
            svm = svm_lib.ManualScratchKernelSVM(C=c, gamma=g, epochs=100, seed=42).fit(X_sc, y)
            f1_mat[i, j] = svm_lib.hitung_metrik_klasifikasi(y, svm.predict(X_sc), target_class=-1)["f1"]

    fig1, ax1 = plt.subplots(figsize=(7.5, 4.8))
    sns.heatmap(f1_mat, annot=True, fmt=".3f", cmap="YlGnBu", xticklabels=g_vals, yticklabels=C_vals, ax=ax1)
    ax1.set_title("Pengaruh Parameter C dan Gamma pada F1-Score Anomali", fontweight="bold")
    ax1.set_xlabel("Gamma")
    ax1.set_ylabel("Cost (C)")
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Support Vector Machine) Heatmap Hyperparameter C dan Gamma.png", dpi=150)
    plt.close(fig1)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    sc = svm_lib.ManualStandardScaler()
    X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)
    svm_rbf = svm_lib.ManualScratchKernelSVM(C=1.0, gamma=0.3, epochs=200, seed=42).fit(X_tr_s, y_tr)
    m_rbf = svm_lib.hitung_metrik_klasifikasi(y_te, svm_rbf.predict(X_te_s), target_class=-1)
    df_perf = pd.DataFrame([{"Metrik": k.capitalize(), "Skor (%)": v * 100} for k, v in m_rbf.items()])

    fig2, ax2 = plt.subplots(figsize=(7.5, 4.6))
    ax2.bar(df_perf["Metrik"], df_perf["Skor (%)"], color=["#4c72b0", "#55a868", "#c44e52", "#8172b3"])
    ax2.set_title("Performa Model Kernel SVM RBF pada Data Uji", fontweight="bold")
    ax2.set_ylabel("Skor (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Support Vector Machine) Performa Model Uji.png", dpi=150)
    plt.close(fig2)

    ab_rows = []
    for label, use_scale in [("Tanpa Scaling", False), ("StandardScaler", True)]:
        Xp = svm_lib.ManualStandardScaler().fit_transform(X) if use_scale else X
        preds = svm_lib.ManualScratchKernelSVM(C=1.0, gamma=0.3, epochs=150, seed=42).fit(Xp, y).predict(Xp)
        ab_rows.append({"Skenario": label, "F1_Anomali": svm_lib.hitung_metrik_klasifikasi(y, preds, target_class=-1)["f1"] * 100})
    df_ab = pd.DataFrame(ab_rows)

    fig3, ax3 = plt.subplots(figsize=(7.5, 4.2))
    ax3.barh(df_ab["Skenario"], df_ab["F1_Anomali"], color=["#dd8452", "#2ca02c"])
    ax3.set_title("Studi Ablasi Pengaruh Scaling Data pada SVM RBF", fontweight="bold")
    ax3.set_xlabel("F1-Score Anomali (%)")
    ax3.set_xlim(0, 105)
    ax3.grid(axis="x", linestyle=":", alpha=0.5)
    fig3.tight_layout()
    fig3.savefig(VIS_DIR / "VISUALISASI - (Support Vector Machine) Ablasi Scaling Data.png", dpi=150)
    plt.close(fig3)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
