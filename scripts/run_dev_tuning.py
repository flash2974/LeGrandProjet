#!/usr/bin/env python3
"""Run hyperparameter tuning on the development partition (Fold 1).

Explores grid of alpha, beta, and subtraction domains, saving the results
and recommending the optimal configuration for final evaluation.
"""

import argparse
import json
from pathlib import Path
import pandas as pd
import torch

from clap_spectral_robustness.data.dataset import ESC50Dataset
from clap_spectral_robustness.model.clap_classifier import ClapZeroShotClassifier
from clap_spectral_robustness.experiment.tune import run_dev_grid_search
from clap_spectral_robustness.data.prompts import ESC50_CLASSES


def main():
    parser = argparse.ArgumentParser(description="Tune spectral subtraction on Dev fold.")
    parser.add_argument("--data-dir", type=str, default="data/ESC-50", help="Path to ESC-50 dataset.")
    parser.add_argument("--output-csv", type=str, default="outputs/metrics/dev_tuning_results.csv")
    parser.add_argument("--samples-per-class", type=int, default=2, help="Balanced samples per class for tuning (default: 2 -> 100 clips total).")
    parser.add_argument("--alphas", nargs="+", type=float, default=[1.0, 1.5, 2.0], help="Grid for alpha.")
    parser.add_argument("--betas", nargs="+", type=float, default=[0.01, 0.05], help="Grid for beta.")
    parser.add_argument("--domains", nargs="+", type=str, default=["power", "magnitude"], help="Domains for subtraction.")
    parser.add_argument("--snr-levels", nargs="+", type=float, default=[20.0, 10.0, 0.0], help="SNRs to evaluate in dB.")
    parser.add_argument("--model-name", type=str, default="laion/clap-htsat-unfused")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    dev_dataset = ESC50Dataset(
        data_dir=args.data_dir,
        folds=[1],
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )
    print(f"Loaded {len(dev_dataset)} audio clips from Development Fold 1 ({args.samples_per_class} per class).")

    classifier = ClapZeroShotClassifier(
        model_name=args.model_name,
        class_names=ESC50_CLASSES,
        batch_size=32,
    )

    df_results = run_dev_grid_search(
        classifier=classifier,
        dev_dataset=dev_dataset,
        noise_types=["white", "pink"],
        snr_levels_db=args.snr_levels,
        alphas=args.alphas,
        betas=args.betas,
        domains=args.domains,
        seed=args.seed,
    )

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(out_path, index=False)
    print(f"\nDev tuning results saved to: {out_path}")

    # Find best configuration by average accuracy across degraded conditions
    denoised_results = df_results[df_results["domain"] != "none (noisy baseline)"]
    agg = (
        denoised_results.groupby(["alpha", "beta", "domain"])[["accuracy", "macro_f1", "mean_snr_gain"]]
        .mean()
        .sort_values(by="accuracy", ascending=False)
    )

    print("\n--- Top Hyperparameter Configurations on Dev Set ---")
    print(agg.head(5))

    best_cfg = agg.index[0]
    config_path = out_path.with_name('best_denoising_config.json')
    config_path.write_text(json.dumps({
        'alpha': float(best_cfg[0]),
        'beta': float(best_cfg[1]),
        'domain': best_cfg[2],
        'dev_folds': [1],
        'selection_metric': 'mean_accuracy_across_noise_and_snr',
        'model_name': args.model_name,
        'seed': args.seed,
        'samples_per_class': args.samples_per_class,
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Frozen configuration saved to: {config_path}')
    print(f"\nRecommended optimal configuration: alpha={best_cfg[0]}, beta={best_cfg[1]}, domain='{best_cfg[2]}'")


if __name__ == "__main__":
    main()
