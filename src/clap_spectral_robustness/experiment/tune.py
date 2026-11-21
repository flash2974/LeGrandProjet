"""Hyperparameter tuning for spectral subtraction on the development partition (Fold 1).

Systematically evaluates grid combinations of alpha (over-subtraction factor),
beta (spectral floor), and subtraction domain (power vs magnitude) to optimize
CLAP classification accuracy and SNR recovery on the development set.
"""

from typing import Dict, List, Optional
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from ..audio.noise import add_noise
from ..audio.spectral_sub import SpectralSubtractor
from ..audio.metrics import compute_snr
from ..data.dataset import ESC50Dataset
from ..model.clap_classifier import ClapZeroShotClassifier


def run_dev_grid_search(
    classifier: ClapZeroShotClassifier,
    dev_dataset: ESC50Dataset,
    noise_types: List[str] = ["white", "pink"],
    snr_levels_db: List[float] = [20.0, 10.0, 0.0],
    alphas: List[float] = [1.0, 1.5, 2.0, 3.0],
    betas: List[float] = [0.01, 0.02, 0.05],
    domains: List[str] = ["power", "magnitude"],
    seed: int = 42,
) -> pd.DataFrame:
    """Perform grid search on development fold to find optimal spectral subtraction hyperparameters.

    Args:
        classifier: Pre-instantiated ClapZeroShotClassifier.
        dev_dataset: ESC50Dataset instance for Fold 1.
        noise_types: Types of noise to test.
        snr_levels_db: SNR conditions (dB).
        alphas: Grid candidates for over-subtraction factor alpha.
        betas: Grid candidates for spectral floor beta.
        domains: 'power' or 'magnitude' subtraction.
        seed: Random seed for noise generation.

    Returns:
        DataFrame summarizing performance (Accuracy, Macro-F1, SNR Gain) for each configuration.
    """
    records = []
    param_grid = list(itertools.product(alphas, betas, domains))

    print(f"Starting Dev Grid Search: {len(param_grid)} configurations across {len(noise_types)} noises and {len(snr_levels_db)} SNRs.")
    print(f"Dev dataset size: {len(dev_dataset)} audio clips.")

    # Pre-extract all dev audio and labels to avoid reloading
    dev_items = []
    for i in range(len(dev_dataset)):
        audio, target, cat, meta = dev_dataset[i]
        dev_items.append((audio, target, cat))

    for noise_type in noise_types:
        for snr_db in snr_levels_db:
            print(f"\n--- Condition: Noise={noise_type}, SNR={snr_db} dB ---")

            # Generate noisy audio and noise references for all dev samples
            noisy_samples = []
            y_true = []
            for idx, (clean_audio, target, _) in enumerate(dev_items):
                sample_seed = seed + idx * 1000
                noisy, noise_ref, clean_scaled = add_noise(
                    clean_audio,
                    noise_type=noise_type,
                    snr_db=snr_db,
                    seed=sample_seed,
                )
                noisy_samples.append((noisy, noise_ref, clean_scaled))
                y_true.append(target)

            # Evaluate baseline noisy performance (without denoising)
            noisy_audios = [item[0] for item in noisy_samples]
            preds_noisy, _ = classifier.predict(noisy_audios)
            acc_noisy = accuracy_score(y_true, preds_noisy)
            f1_noisy = f1_score(y_true, preds_noisy, average="macro", zero_division=0)

            records.append({
                "noise_type": noise_type,
                "snr_db": snr_db,
                "alpha": 0.0,
                "beta": 0.0,
                "domain": "none (noisy baseline)",
                "accuracy": acc_noisy,
                "macro_f1": f1_noisy,
                "mean_snr_gain": 0.0,
            })

            # Evaluate each hyperparameter combination
            for alpha, beta, domain in tqdm(param_grid, desc=f"Grid ({noise_type} @ {snr_db}dB)"):
                subtractor = SpectralSubtractor(
                    alpha=alpha,
                    beta=beta,
                    subtraction_domain=domain,
                )

                denoised_audios = []
                snr_gains = []

                for noisy, noise_ref, clean in noisy_samples:
                    denoised = subtractor.denoise(noisy, noise_ref)
                    denoised_audios.append(denoised)

                    in_snr = compute_snr(clean, noisy)
                    out_snr = compute_snr(clean, denoised)
                    snr_gains.append(out_snr - in_snr)

                preds_denoised, _ = classifier.predict(denoised_audios)
                acc_denoised = accuracy_score(y_true, preds_denoised)
                f1_denoised = f1_score(y_true, preds_denoised, average="macro", zero_division=0)
                mean_snr_gain = float(np.mean(snr_gains))

                records.append({
                    "noise_type": noise_type,
                    "snr_db": snr_db,
                    "alpha": alpha,
                    "beta": beta,
                    "domain": domain,
                    "accuracy": acc_denoised,
                    "macro_f1": f1_denoised,
                    "mean_snr_gain": mean_snr_gain,
                })

    df_results = pd.DataFrame(records)
    return df_results
