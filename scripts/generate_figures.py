#!/usr/bin/env python3
"""Generate all publication-ready figures, plots, and spectrogram visualizations."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from clap_spectral_robustness.data.dataset import ESC50Dataset
from clap_spectral_robustness.audio.noise import add_noise
from clap_spectral_robustness.audio.spectral_sub import SpectralSubtractor
from clap_spectral_robustness.visualization.plots import (
    plot_accuracy_and_f1_vs_snr,
    plot_snr_gain_summary,
    plot_taxonomy_performance,
    plot_confusion_matrix_heatmap,
)
from clap_spectral_robustness.visualization.spectrograms import plot_triplet_spectrograms


def main():
    parser = argparse.ArgumentParser(description="Generate plots and spectrograms from experiment outputs.")
    parser.add_argument("--metrics-dir", type=str, default="outputs/metrics", help="Directory containing CSV outputs.")
    parser.add_argument("--figures-dir", type=str, default="outputs/figures", help="Directory to save figures.")
    parser.add_argument("--data-dir", type=str, default="data/ESC-50", help="Path to ESC-50 dataset.")
    args = parser.parse_args()

    metrics_dir = Path(args.metrics_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary_file = metrics_dir / "summary_metrics.csv"
    detailed_file = metrics_dir / "detailed_predictions.csv"

    if summary_file.exists():
        print(f"Loading summary metrics from {summary_file}...")
        df_summary = pd.read_csv(summary_file)

        # 1. Accuracy & F1 vs SNR Curves
        fig_curves = plot_accuracy_and_f1_vs_snr(df_summary, save_path=figures_dir / "accuracy_f1_vs_snr.png")
        print("Generated: outputs/figures/accuracy_f1_vs_snr.png")

        # 2. SNR & SegSNR gain bar chart
        fig_snr = plot_snr_gain_summary(df_summary, save_path=figures_dir / "snr_improvement_bars.png")
        print("Generated: outputs/figures/snr_improvement_bars.png")

    if detailed_file.exists():
        print(f"Loading detailed predictions from {detailed_file}...")
        df_detailed = pd.read_csv(detailed_file)

        # 3. Taxonomy Performance Breakdown
        fig_tax = plot_taxonomy_performance(df_detailed, save_path=figures_dir / "taxonomy_breakdown.png")
        print("Generated: outputs/figures/taxonomy_breakdown.png")

        # 4. Confusion Matrix (Clean vs Noisy @ 0 dB)
        sub_noisy_0db = df_detailed[(df_detailed["condition"] == "noisy") & (df_detailed["target_snr_db"] == 0.0)]
        if len(sub_noisy_0db) > 0:
            fig_cm = plot_confusion_matrix_heatmap(
                y_true=sub_noisy_0db["y_true"].tolist(),
                y_pred=sub_noisy_0db["y_pred"].tolist(),
                title="Confusion Matrix - Corrupted Audio (SNR = 0 dB)",
                save_path=figures_dir / "confusion_matrix_noisy_0db.png",
                max_classes=12,
            )
            print("Generated: outputs/figures/confusion_matrix_noisy_0db.png")

    # 5. Generate sample spectrogram triplets from dataset if available
    data_path = Path(args.data_dir)
    if (data_path / "meta" / "esc50.csv").exists():
        print("Generating representative spectrogram triplets...")
        dataset = ESC50Dataset(data_dir=data_path, folds=[1, 2])
        subtractor = SpectralSubtractor(alpha=1.5, beta=0.02, subtraction_domain="power")

        # Select a few distinct categories (e.g. Dog bark, Thunderstorm, Siren)
        sample_targets = ["dog", "thunderstorm", "siren"]
        for target_cat in sample_targets:
            matching = [i for i in range(len(dataset)) if dataset.get_record(i)["category"] == target_cat]
            if matching:
                idx = matching[0]
                audio, target, cat, meta = dataset[idx]

                # White noise @ 10 dB
                noisy_w, n_ref_w, _ = add_noise(audio, noise_type="white", snr_db=10.0, seed=42)
                denoised_w = subtractor.denoise(noisy_w, n_ref_w)
                plot_triplet_spectrograms(
                    clean=audio,
                    noisy=noisy_w,
                    denoised=denoised_w,
                    sr=dataset.target_sr,
                    title_prefix=f"Class: '{cat.capitalize()}'",
                    noise_label="White Noise @ 10 dB",
                    save_path=figures_dir / f"spectrogram_{cat}_white_10db.png",
                )
                print(f"Generated: outputs/figures/spectrogram_{cat}_white_10db.png")

                # Pink noise @ 0 dB
                noisy_p, n_ref_p, _ = add_noise(audio, noise_type="pink", snr_db=0.0, seed=42)
                denoised_p = subtractor.denoise(noisy_p, n_ref_p)
                plot_triplet_spectrograms(
                    clean=audio,
                    noisy=noisy_p,
                    denoised=denoised_p,
                    sr=dataset.target_sr,
                    title_prefix=f"Class: '{cat.capitalize()}'",
                    noise_label="Pink Noise @ 0 dB",
                    save_path=figures_dir / f"spectrogram_{cat}_pink_0db.png",
                )
                print(f"Generated: outputs/figures/spectrogram_{cat}_pink_0db.png")

    print(f"\nAll figures successfully exported to: {figures_dir}")


if __name__ == "__main__":
    main()
