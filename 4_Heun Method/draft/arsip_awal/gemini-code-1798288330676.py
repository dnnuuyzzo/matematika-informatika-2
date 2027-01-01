from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_convergence(rows: list[dict], out_path: Path):
    hs = np.array([r["h"] for r in rows])
    rmses = np.array([r["rmse"] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(hs, rmses, "o-", label="Heun RMSE")
    # Garis referensi kemiringan O(h^2)
    ref = rmses[0] * (hs / hs[0]) ** 2
    ax.loglog(hs, ref, "--", label="Referensi O(h²)")
    ax.invert_xaxis()
    ax.set_xlabel("Step size h (s)")
    ax.set_ylabel("RMSE simpangan (m)")
    ax.set_title("Konvergensi Metode Heun terhadap h")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_algorithms(results: dict, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for name, res in results.items():
        ax1.plot(res["t"], res["y"][:, 0], label=f"{name} (RMSE={res['metrics']['rmse']:.4f})")
    ax1.set_ylabel("Simpangan x (m)")
    ax1.set_title("Perbandingan Trajektori Solver ODE")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, ncol=2)

    names = list(results.keys())
    rmses = [results[n]["metrics"]["rmse"] for n in names]
    ax2.bar(names, rmses)
    ax2.set_yscale("log")
    ax2.set_ylabel("RMSE (log)")
    ax2.set_title("Akumulasi Galat per Metode")
    ax2.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_regimes(output: dict, out_path: Path):
    names = list(output.keys())
    fig, axes = plt.subplots(len(names), 1, figsize=(8, 9), sharex=True)
    for ax, name in zip(axes, names):
        d = output[name]
        ax.plot(d["t"], d["x_ref"], label="Referensi RK4 (h/4)", linewidth=1.3)
        ax.plot(d["t"], d["x_heun"], "--", label="Heun", linewidth=1.1)
        ax.set_ylabel("x (m)")
        ax.set_title(f"{name} — RMSE={d['metrics']['rmse']:.4f}, Drift E={d['energy_drift']:.2f}")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Waktu t (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)