import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
VIS_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

mc = importlib.import_module("LIBRARY - (Monte Carlo Integration) Math Library")


def load_dataset() -> pd.DataFrame:
    return pd.DataFrame({
        "Bulan": ["April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember", "Januari", "Februari", "Maret"],
        "Jumlah_Antrian": [680, 725, 681, 590, 751, 725, 630, 721, 730, 746, 561, 666],
    })


def save_plots(mc_table: pd.DataFrame, sim_df: pd.DataFrame) -> None:
    months = sim_df["Bulan"]
    x = np.arange(len(months))

    fig1, ax1 = plt.subplots(figsize=(10, 5.2))
    ax1.plot(x, sim_df["Data_Real_DR"], marker="o", linewidth=2, label="Data Aktual (DR)", color="#1f77b4")
    ax1.plot(x, sim_df["Hasil_Simulasi_HS"], marker="s", linestyle="--", linewidth=2, label="Hasil Simulasi (HS)", color="#ff7f0e")
    ax1.set_title("Perbandingan Data Aktual vs Hasil Prediksi Monte Carlo", fontweight="bold")
    ax1.set_ylabel("Jumlah Antrian Kendaraan")
    ax1.set_xticks(x)
    ax1.set_xticklabels(months, rotation=30, ha="right")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()
    for i, (dr, hs) in enumerate(zip(sim_df["Data_Real_DR"], sim_df["Hasil_Simulasi_HS"])):
        ax1.annotate(str(dr), (i, dr), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color="#1f77b4")
        ax1.annotate(str(hs), (i, hs), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8, color="#d95f02")
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Monte Carlo Integration) Perbandingan Aktual vs Simulasi.png", dpi=150)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(10, 5.2))
    ax2.bar(x, mc_table["DP"], color="#4c72b0", alpha=0.85, label="Distribusi Probabilitas (DP)")
    ax2.set_ylabel("Distribusi Probabilitas (DP)", color="#4c72b0")
    ax2.set_xticks(x)
    ax2.set_xticklabels(months, rotation=30, ha="right")
    ax2.set_title("Distribusi Probabilitas dan Distribusi Kumulatif per Bulan", fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax2_t = ax2.twinx()
    ax2_t.plot(x, mc_table["DK"], color="#c44e52", marker="o", linewidth=2, label="Distribusi Kumulatif (DK)")
    ax2_t.set_ylabel("Distribusi Kumulatif (DK)", color="#c44e52")
    ax2_t.set_ylim(0, 1.1)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_t.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left")
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Monte Carlo Integration) Distribusi Probabilitas dan Kumulatif.png", dpi=150)
    plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(10, 4.8))
    for i, row in mc_table.iterrows():
        ax3.barh(i, row["high"] - row["low"], left=row["low"], height=0.55, color="#4c72b0", alpha=0.75, edgecolor="black")
        ax3.text(row["low"] + (row["high"] - row["low"]) / 2, i, f"{row['value']}", ha="center", va="center", fontsize=9, fontweight="bold", color="white")
    ax3.set_yticks(range(len(months)))
    ax3.set_yticklabels(months)
    ax3.set_xlabel("Interval Angka Acak [0, 1]")
    ax3.set_title("Interval Angka Acak per Bulan", fontweight="bold")
    ax3.set_xlim(0, 1.05)
    ax3.grid(True, axis="x", linestyle=":", alpha=0.6)
    fig3.tight_layout()
    fig3.savefig(VIS_DIR / "VISUALISASI - (Monte Carlo Integration) Interval Angka Acak.png", dpi=150)
    plt.close(fig3)


def main() -> None:
    df = load_dataset()
    values = df["Jumlah_Antrian"].tolist()
    ks_custom = mc.ks_test_result([float(v) for v in values])
    print(f"Normalitas KS -> D={ks_custom['ks_statistic']:.4f} (p={ks_custom['p_value']:.4f}, normal={ks_custom['is_normal']})")

    table_rows = mc.build_empirical_table(values, round_dp=3)
    mc_table = pd.DataFrame(table_rows)
    z_seq = mc.lcm_generate(len(values), a=25, c=15, m=96, z0=1)
    u_seq = mc.lcm_normalize(z_seq, 96)
    hs_seq = [mc.inverse_transform_sample(table_rows, u) for u in u_seq]

    sim_df = pd.DataFrame({
        "Bulan": df["Bulan"],
        "Zi": z_seq,
        "Ui": [round(u, 5) for u in u_seq],
        "Hasil_Simulasi_HS": hs_seq,
        "Data_Real_DR": values,
    })
    print("\n" + sim_df.to_string(index=False))

    metrics = mc.compute_metrics([float(v) for v in values], [float(v) for v in hs_seq])
    print(f"\nAkurasi={metrics['Akurasi_%']:.2f}% | MAE={metrics['MAE']:.2f} | RMSE={metrics['RMSE']:.2f} | MAPE={metrics['MAPE_%']:.2f}%")
    save_plots(mc_table, sim_df)
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
