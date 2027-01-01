import csv
import importlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

math_lib = importlib.import_module("LIBRARY - (Finite Element Method) Math Library")


def gen_bc(nx, ny, t_left=212.0, t_right=70.0):
    bc_nodes, bc_vals = [], []
    for j in range(ny):
        bc_nodes.extend([j * nx, j * nx + (nx - 1)])
        bc_vals.extend([t_left, t_right])
    return bc_nodes, bc_vals


def plot_contour_temperature(coords, elements, T, title, path):
    triang = tri.Triangulation(coords[:, 0], coords[:, 1], elements)
    fig, ax = plt.subplots(figsize=(8.0, 5.4), dpi=150)
    contour = ax.tricontourf(triang, T, levels=20, cmap="plasma")
    ax.triplot(triang, color="white", lw=0.6, alpha=0.65)
    fig.colorbar(contour, ax=ax, label="Temperatur (°F)")
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_profil_radial(coords, T, nx, ny, path):
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=150)
    for j in range(ny):
        idx = [j * nx + i for i in range(nx)]
        r = np.sqrt(coords[idx, 0] ** 2 + coords[idx, 1] ** 2)
        ax.plot(r, T[idx], "o-", lw=1.8, label=f"Baris Sudut {j + 1}")
    ax.set_xlabel("Radius (r)")
    ax.set_ylabel("Temperatur (°F)")
    ax.set_title(f"Profil Distribusi Temperatur Radial (Nx={nx}, Ny={ny})", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    skenario = [(5, 3), (5, 5), (9, 7)]
    ringkasan = []
    for nx, ny in skenario:
        coords = math_lib.gen_xy(nx, ny)
        elements = math_lib.gen_nod(nx, ny)
        bc_nodes, bc_vals = gen_bc(nx, ny)
        T = math_lib.solve_fem(coords, elements, bc_nodes, bc_vals)

        plot_contour_temperature(
            coords,
            elements,
            T,
            f"Distribusi Temperatur FEM 2D (Nx={nx}, Ny={ny}, {len(elements)} Elemen)",
            VIS_DIR / f"VISUALISASI - (Finite Element Method) Kontur Temperatur Nx{nx} Ny{ny}.png",
        )
        if (nx, ny) == (5, 5):
            plot_profil_radial(coords, T, nx, ny, VIS_DIR / "VISUALISASI - (Finite Element Method) Profil Temperatur Radial Nx5 Ny5.png")

        ringkasan.append({
            "mesh": f"Nx={nx}, Ny={ny}",
            "nodes": coords.shape[0],
            "elements": elements.shape[0],
            "t_min": float(T.min()),
            "t_max": float(T.max()),
            "t_mean": float(T.mean()),
        })

    csv_path = OUT_DIR / "DATA - (Finite Element Method) Ringkasan Temperatur Mesh.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Mesh", "Jumlah Node", "Jumlah Elemen", "T Min", "T Max", "T Rata-rata"])
        for r in ringkasan:
            writer.writerow([r["mesh"], r["nodes"], r["elements"], f"{r['t_min']:.3f}", f"{r['t_max']:.3f}", f"{r['t_mean']:.3f}"])

    print("SIMULASI FINITE ELEMENT METHOD KONDUKSI PANAS 2D")
    for r in ringkasan:
        print(f"{r['mesh']:12s} | nodes={r['nodes']:2d} | elems={r['elements']:2d} | T_mean={r['t_mean']:.2f} °F")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
