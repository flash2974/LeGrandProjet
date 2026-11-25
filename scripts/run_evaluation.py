#!/usr/bin/env python3
"""Run the complete benchmark evaluation of CLAP zero-shot classification:
Original Clean vs. Noisy vs. Spectral Subtraction Denoised.
"""

import argparse
from pathlib import Path
import json
import pandas as pd
import torch

from clap_spectral_robustness.data.dataset import ESC50Dataset
from clap_spectral_robustness.data.prompts import ESC50_CLASSES
from clap_spectral_robustness.model.clap_classifier import ClapZeroShotClassifier
from clap_spectral_robustness.audio.spectral_sub import SpectralSubtractor
from clap_spectral_robustness.experiment.runner import run_full_benchmark
from clap_spectral_robustness.config import load_frozen_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate CLAP zero-shot robustness and spectral denoising.")
    parser.add_argument("--data-dir", type=str, default="data/ESC-50", help="Path to ESC-50 dataset.")
    parser.add_argument("--folds", nargs="+", type=int, default=[2, 3, 4, 5], help="Folds for evaluation (default: 2 3 4 5).")
    parser.add_argument("--samples-per-class", type=int, default=None, help="Optional balanced subsampling per class.")
    parser.add_argument("--alpha", type=float, default=1.5, help="Over-subtraction factor alpha (frozen from dev).")
    parser.add_argument("--beta", type=float, default=0.02, help="Spectral floor factor beta (frozen from dev).")
    parser.add_argument("--domain", type=str, default="power", choices=["power", "magnitude"], help="Spectral subtraction domain.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory for results.")
    parser.add_argument("--model-name", type=str, default="laion/clap-htsat-unfused")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument('--denoising-config', type=Path,
                        help='Frozen best_denoising_config.json produced by dev tuning; overrides alpha/beta/domain.')
    args = parser.parse_args()

    frozen_config = None
    if args.denoising_config:
        try:
            frozen_config = load_frozen_config(args.denoising_config, args.folds, args.model_name)
        except (ValueError, KeyError, OSError) as error:
            parser.error(str(error))
        args.alpha = float(frozen_config['alpha'])
        args.beta = float(frozen_config['beta'])
        args.domain = frozen_config['domain']
    else:
        print('NOTE: manually supplied/default parameters; selection on development is not verified.')

    out_dir = Path(args.output_dir)
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    print("=== CLAP Noise Robustness & Spectral Denoising Benchmark ===")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Evaluation Folds: {args.folds}")
    print(f"Spectral Subtractor Config: alpha={args.alpha}, beta={args.beta}, domain={args.domain}")

    eval_dataset = ESC50Dataset(
        data_dir=args.data_dir,
        folds=args.folds,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )
    print(f"Loaded {len(eval_dataset)} evaluation audio clips.")

    classifier = ClapZeroShotClassifier(
        model_name=args.model_name,
        class_names=ESC50_CLASSES,
    )

    subtractor = SpectralSubtractor(
        alpha=args.alpha,
        beta=args.beta,
        subtraction_domain=args.domain,
    )

    df_summary, df_detailed = run_full_benchmark(
        classifier=classifier,
        dataset=eval_dataset,
        subtractor=subtractor,
        noise_types=["white", "pink"],
        snr_levels_db=[20.0, 10.0, 0.0],
        seed=args.seed,
    )

    # Save metrics
    summary_path = metrics_dir / "summary_metrics.csv"
    detailed_path = metrics_dir / "detailed_predictions.csv"
    config_path = metrics_dir / "experiment_config.json"

    df_summary.to_csv(summary_path, index=False)
    df_detailed.to_csv(detailed_path, index=False)

    with open(config_path, "w") as f:
        json.dump({
            "model_name": args.model_name,
            "folds": args.folds,
            "samples_per_class": args.samples_per_class,
            "alpha": args.alpha,
            "beta": args.beta,
            "domain": args.domain,
            "seed": args.seed,
            "num_eval_clips": len(eval_dataset),
            "development_selection": frozen_config,
            "prompt_template": classifier.prompt_template,
            "class_names": classifier.class_names,
            "sample_filenames": [row['filename'] for row in eval_dataset.metadata],
            "noise_protocol": "independent_seedsequence_streams_v1",
        }, f, indent=2)

    print("\nBenchmark completed successfully!")
    print(f"Summary saved to: {summary_path}")
    print(f"Detailed predictions saved to: {detailed_path}")
    print("\n--- Summary Results ---")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()
