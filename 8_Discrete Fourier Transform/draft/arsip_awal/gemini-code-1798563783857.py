import csv
import json
from pathlib import Path
from experiments.audio_io import load_vowel_dataset
from experiments.exp_algorithms import run_algorithm_comparison
from experiments.exp_dataset_ablation import run_ablation_and_noise_study
from experiments.exp_hyperparams import run_hyperparam_experiment
from experiments.visualizer import plot_complexity_benchmark, plot_similarity_heatmap, plot_spectra_grid


def save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "raw_vowels"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_vowel_dataset(data_dir, target_sr=16000)
    if not dataset:
        raise FileNotFoundError(
            f"Tidak ada file .wav di {data_dir}. Masukkan rekaman suara asli (misal a.wav, i.wav, u.wav, e.wav, o.wav)."
        )

    hp_rows = run_hyperparam_experiment(dataset)
    alg_res = run_algorithm_comparison(dataset)
    abl_rows = run_ablation_and_noise_study(dataset)

    save_csv(hp_rows, out_dir / "exp1_hyperparams.csv")
    save_csv(alg_res["f0_comparison"], out_dir / "exp2_f0_comparison.csv")
    save_csv(abl_rows, out_dir / "exp3_ablation_noise.csv")
    (out_dir / "summary.json").write_text(json.dumps(alg_res, indent=2), encoding="utf-8")

    plot_spectra_grid(dataset, out_dir / "spectra_vowels.png")
    plot_complexity_benchmark(alg_res["complexity_benchmark"], out_dir / "dft_vs_fft.png")
    plot_similarity_heatmap(
        alg_res["cosine_similarity_labels"],
        alg_res["cosine_similarity_matrix"],
        out_dir / "cosine_similarity.png",
    )
    print(f"Selesai. Output tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()