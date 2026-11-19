#!/usr/bin/env python3
"""Script to download, verify, and inspect the ESC-50 dataset."""

import argparse
from pathlib import Path
from clap_spectral_robustness.data.dataset import download_and_extract_esc50, ESC50Dataset
from clap_spectral_robustness.data.prompts import TAXONOMY


def main():
    parser = argparse.ArgumentParser(description="Download and verify ESC-50 dataset.")
    parser.add_argument("--data-dir", type=str, default="data/ESC-50", help="Destination path for ESC-50.")
    args = parser.parse_args()

    data_path = Path(args.data_dir)
    print(f"Ensuring ESC-50 is available at {data_path}...")
    dest = download_and_extract_esc50(data_path)

    print("\n--- Verifying Dataset Splits ---")
    dataset_all = ESC50Dataset(data_dir=dest)
    print(f"Total audio files: {len(dataset_all)}")

    dev_dataset = ESC50Dataset(data_dir=dest, folds=[1])
    eval_dataset = ESC50Dataset(data_dir=dest, folds=[2, 3, 4, 5])
    print(f"Development set (Fold 1): {len(dev_dataset)} clips (40 clips x 50 classes)")
    print(f"Evaluation set (Folds 2-5): {len(eval_dataset)} clips (160 clips x 50 classes)")

    print("\n--- Acoustic Taxonomy Breakdown ---")
    for group, classes in TAXONOMY.items():
        print(f"  • {group} ({len(classes)} classes): {', '.join(classes[:4])} ...")

    print("\nESC-50 dataset verification complete! Ready for experiments.")


if __name__ == "__main__":
    main()
