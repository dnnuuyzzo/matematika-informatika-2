import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

svm_lib = importlib.import_module("LIBRARY - (Support Vector Machine) Math Library")


def main() -> None:
    print("SIMULASI KERNEL SVM (RBF) DARI NOL")
    a = np.array([[0.0, 0.0]])
    print(f"Kernel RBF (dekat) = {svm_lib.rbf_kernel_matrix(a, np.array([[0.2, 0.0]]), 0.3)[0, 0]:.4f}")
    print(f"Kernel RBF (jauh)  = {svm_lib.rbf_kernel_matrix(a, np.array([[5.0, 5.0]]), 0.3)[0, 0]:.4f}")

    X = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0], [0.5, 1.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array([1, -1, 1, -1, -1, -1])
    scaler = svm_lib.ManualStandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = svm_lib.ManualScratchKernelSVM(C=1.0, gamma=0.5, lr=0.05, epochs=500, seed=42).fit(X_scaled, y)
    print(f"Loss akhir: {model.history_loss_[-1]:.4f}")

    fig1, ax1 = plt.subplots(figsize=(7.2, 4.5))
    ax1.plot(model.history_loss_, color="#1f77b4", linewidth=2)
    ax1.set_title("Kurva Konvergensi Hinge Loss (Kernel SVM RBF)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Support Vector Machine) Kurva Konvergensi Loss.png", dpi=150)
    plt.close(fig1)

    xx, yy = np.meshgrid(np.linspace(-0.4, 1.4, 150), np.linspace(-0.4, 1.4, 150))
    grid_scaled = scaler.transform(np.column_stack([xx.ravel(), yy.ravel()]))
    zz = model.decision_function(grid_scaled).reshape(xx.shape)

    fig2, ax2 = plt.subplots(figsize=(7, 5.2))
    ax2.contourf(xx, yy, zz, levels=20, cmap="RdBu", alpha=0.65)
    ax2.contour(xx, yy, zz, levels=[0.0], colors="black", linewidths=2)
    ax2.scatter(X[y == 1, 0], X[y == 1, 1], c="tab:blue", edgecolors="white", s=70, label="Kelas 1 (Normal)")
    ax2.scatter(X[y == -1, 0], X[y == -1, 1], c="tab:red", edgecolors="white", s=70, label="Kelas -1 (Anomali)")
    ax2.set_title("Batas Keputusan Kernel SVM RBF (C=1.0, gamma=0.5)", fontweight="bold")
    ax2.set_xlabel("Fitur 1")
    ax2.set_ylabel("Fitur 2")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Support Vector Machine) Batas Keputusan Decision Boundary.png", dpi=150)
    plt.close(fig2)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
