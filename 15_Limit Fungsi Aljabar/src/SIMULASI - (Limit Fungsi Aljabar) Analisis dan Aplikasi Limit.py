import importlib
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

lim = importlib.import_module("LIBRARY - (Limit Fungsi Aljabar) Math Library")
KL = lim.KalkulatorLimit


def plot_limit_case(fn, c, x_min, x_max, judul, fname, tipe="kontinu", nilai_limit=None, asimtot_tegak=None) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if tipe == "asimtot" and asimtot_tegak is not None:
        xl = np.linspace(x_min, asimtot_tegak - 0.02, 300)
        xr = np.linspace(asimtot_tegak + 0.02, x_max, 300)
        ax.plot(xl, [KL.evaluasi_fungsi(fn, xi) for xi in xl], color="#1976D2", lw=2, label="f(x)")
        ax.plot(xr, [KL.evaluasi_fungsi(fn, xi) for xi in xr], color="#1976D2", lw=2)
        ax.axvline(asimtot_tegak, color="red", linestyle="--", lw=1.5, label=f"Asimtot Tegak x = {asimtot_tegak}")
        ax.set_ylim(-10, 10)
    else:
        xs = np.linspace(x_min, x_max, 500)
        ys = [float("nan") if (tipe == "hole" and abs(xi - c) < 1e-4) else KL.evaluasi_fungsi(fn, xi) for xi in xs]
        ax.plot(xs, ys, color="#1976D2", lw=2, label="f(x)")

    if tipe == "kontinu" and nilai_limit is not None:
        ax.plot(c, nilai_limit, "go", markersize=8, label=f"Titik Limit ({c}, {nilai_limit:.2f})")
    elif tipe == "hole" and nilai_limit is not None:
        ax.plot(c, nilai_limit, marker="o", markersize=8, markerfacecolor="none", markeredgecolor="red", markeredgewidth=2, label=f"Lubang ({c}, {nilai_limit:.2f})")
    elif tipe == "tak_hingga" and nilai_limit is not None:
        ax.axhline(nilai_limit, color="forestgreen", linestyle="--", lw=1.5, label=f"Asimtot Datar y = {nilai_limit:.2f}")

    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(judul, fontweight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(VIS_DIR / f"VISUALISASI - (Limit Fungsi Aljabar) {fname}", dpi=150)
    plt.close(fig)


def main() -> None:
    print("SIMULASI DAN ANALISIS LIMIT FUNGSI ALJABAR")
    x_sym = sp.Symbol("x")
    cases = [
        ("x**2 + 2*x - 1", lambda x: x**2 + 2*x - 1, 2.0, 0.0, 4.0, "Kasus 1 Limit Fungsi Kontinu", "Kasus 1 Limit Kontinu.png", "kontinu"),
        ("(x**2 - 4)/(x - 2)", lambda x: (x**2 - 4) / (x - 2), 2.0, 0.0, 4.0, "Kasus 2 Limit Bentuk Tak Tentu (0/0)", "Kasus 2 Limit Tak Tentu Nol.png", "hole"),
        ("1/(x - 3)", lambda x: 1.0 / (x - 3), 3.0, 1.0, 5.0, "Kasus 3 Limit Asimtot Tegak", "Kasus 3 Limit Asimtot Tegak.png", "asimtot"),
        ("sin(x)/x", lambda x: math.sin(x) / x, 0.0, -10.0, 10.0, "Kasus 5 Limit Trigonometri sin(x)/x", "Kasus 5 Limit Trigonometri.png", "hole"),
    ]
    rows = []
    for expr_s, fn, c, xmin, xmax, title, fname, tipe in cases:
        num = KL.hitung_limit_titik(expr_s, c)
        sym = sp.limit(sp.sympify(expr_s), x_sym, c)
        rows.append({"Kasus": expr_s, "Titik": c, "Numerik": round(num, 6) if not math.isnan(num) else "Tidak Ada", "Simbolik": str(sym)})
        plot_limit_case(fn, c, xmin, xmax, title, fname, tipe=tipe, nilai_limit=(None if math.isnan(num) else num), asimtot_tegak=(c if tipe == "asimtot" else None))

    f4_str = "(3*x**2 + 5*x - 2)/(2*x**2 - 7*x + 3)"
    num4 = KL.hitung_limit_tak_hingga(f4_str, positif=True)
    sym4 = sp.limit(sp.sympify(f4_str), x_sym, sp.oo)
    rows.append({"Kasus": f4_str, "Titik": "oo", "Numerik": round(num4, 6), "Simbolik": str(sym4)})
    plot_limit_case(lambda x: (3*x**2 + 5*x - 2) / (2*x**2 - 7*x + 3), 10.0, 0.0, 50.0, "Kasus 4 Limit di Tak Hingga", "Kasus 4 Limit Tak Hingga.png", tipe="tak_hingga", nilai_limit=float(sym4))

    print(pd.DataFrame(rows).to_string(index=False))

    # Kasus 6: Pembulatan Astronomi & Kasus 7: Lensa Kacamata
    rotasi = 23 + 56 / 60 + 4 / 3600
    revolusi = 365 + 5 / 24 + 48 / (24 * 60) + 45.2 / (24 * 3600)
    print(f"\nPembulatan Astronomi | Rotasi={rotasi:.4f} -> {round(rotasi)} jam | Revolusi={revolusi:.4f} -> {round(revolusi)} hari")

    fokus_plot = np.linspace(0.4, 2.0, 500)
    p_teo = 1.0 / fokus_plot
    p_kom = np.round(p_teo * 4.0) / 4.0
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(fokus_plot, p_teo, color="#1976D2", lw=2.2, label="Daya Teoretis P = 1/f")
    ax.step(fokus_plot, p_kom, where="mid", color="#388E3C", lw=2.0, label="Daya Lensa Komersial (Kelipatan 0.25 D)")
    for ft, col in [(0.8, "#D32F2F"), (0.7, "#FF8F00")]:
        pt, pk = KL.hitung_daya_lensa(ft)
        ax.plot([ft, ft], [pt, pk], color=col, linestyle=":", lw=1.4)
        ax.scatter([ft], [pk], color=col, s=55, zorder=5, label=f"f={ft}m -> {pk:.2f} D")
    ax.set_title("Aplikasi Pembulatan Limit Diskret Daya Lensa Kacamata", fontweight="bold")
    ax.set_xlabel("Panjang Fokus f (meter)")
    ax.set_ylabel("Kekuatan Lensa P (Dioptri)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIS_DIR / "VISUALISASI - (Limit Fungsi Aljabar) Aplikasi Daya Lensa Kacamata.png", dpi=150)
    plt.close(fig)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
