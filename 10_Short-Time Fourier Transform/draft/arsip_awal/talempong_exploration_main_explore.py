"""
main_explore.py
Entry point utama untuk menjalankan seluruh rangkaian eksperimen eksploratif
dan menyimpan grafik serta ringkasan hasil ke terminal.
"""

from experiments import (
    exp1_stft_hyperparameters,
    exp2_ablation_padding_and_agg,
    exp3_algorithm_comparison_noise,
    exp4_tuning_analysis
)
from visualization import plot_exp1, plot_exp2, plot_exp3, plot_exp4

def main():
    print("=== Menjalankan Eksperimen 1: Hyperparameter STFT ===")
    df1 = exp1_stft_hyperparameters()
    print(df1.groupby('nperseg')['mae_hz'].mean().to_string())
    plot_exp1(df1)
    
    print("\n=== Menjalankan Eksperimen 2: Ablation Zero-Padding & Agregasi ===")
    df2 = exp2_ablation_padding_and_agg()
    print(df2.pivot(index='padding_factor', columns='frame_agg', values='mae_cents').to_string())
    plot_exp2(df2)
    
    print("\n=== Menjalankan Eksperimen 3: Perbandingan Algoritma & Noise ===")
    df3 = exp3_algorithm_comparison_noise()
    print(df3.pivot(index='snr', columns='algorithm', values='mae_cents').to_string())
    plot_exp3(df3)
    
    print("\n=== Menjalankan Eksperimen 4: Analisis Tangga Nada (Cents) ===")
    df4 = exp4_tuning_analysis()
    print(df4[['talempong', 'recorded_hz', 'standard_hz', 'error_pct', 'cents_diff']].to_string(index=False))
    plot_exp4(df4)
    
    print("\nSelesai! Semua grafik disimpan sebagai file PNG.")

if __name__ == "__main__":
    main()
