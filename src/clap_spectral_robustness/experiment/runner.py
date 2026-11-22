"""Full experiment runner evaluating CLAP zero-shot classification under 3 conditions:
1. Clean audio
2. Noisy audio (White, Pink @ 20, 10, 0 dB)
3. Denoised audio (Spectral Subtraction)

Collects overall metrics (Accuracy, Macro-F1), per-category metrics, taxonomy metrics,
and audio quality metrics (SNR, SegSNR).
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tqdm import tqdm

from ..audio.noise import add_noise
from ..audio.spectral_sub import SpectralSubtractor
from ..audio.metrics import compute_snr, compute_segmental_snr
from ..data.dataset import ESC50Dataset
from ..data.prompts import ESC50_CLASSES, CLASS_TO_CATEGORY
from ..model.clap_classifier import ClapZeroShotClassifier


def evaluate_clean_condition(
    classifier: ClapZeroShotClassifier,
    dataset: ESC50Dataset,
) -> Tuple[Dict, pd.DataFrame]:
    """Evaluate CLAP zero-shot classification on pristine, uncorrupted audio."""
    print("\n--- Evaluating Condition 1: Clean Audio (Reference) ---")
    audios = []
    y_true = []
    meta_rows = []

    for idx in range(len(dataset)):
        audio, target, cat, meta = dataset[idx]
        audios.append(audio)
        y_true.append(target)
        meta_rows.append(meta)

    preds, probs = classifier.predict(audios)
    acc = accuracy_score(y_true, preds)
    f1 = f1_score(y_true, preds, average="macro", zero_division=0)

    summary = {
        "condition": "clean",
        "noise_type": "none",
        "snr_db": np.inf,
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "mean_snr": np.inf,
        "mean_segsnr": np.inf,
    }

    per_sample_records = []
    for i, meta in enumerate(meta_rows):
        rec = dict(meta)
        rec.update({
            "condition": "clean",
            "noise_type": "none",
            "target_snr_db": np.inf,
            "y_true": y_true[i],
            "y_pred": int(preds[i]),
            "correct": bool(y_true[i] == preds[i]),
            "confidence": float(np.max(probs[i])),
            "snr": np.inf,
            "segsnr": np.inf,
        })
        per_sample_records.append(rec)

    return summary, pd.DataFrame(per_sample_records)


def run_full_benchmark(
    classifier: ClapZeroShotClassifier,
    dataset: ESC50Dataset,
    subtractor: SpectralSubtractor,
    noise_types: List[str] = ["white", "pink"],
    snr_levels_db: List[float] = [20.0, 10.0, 0.0],
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the complete benchmark protocol comparing Clean, Noisy, and Denoised audio.

    Args:
        classifier: Initialized ClapZeroShotClassifier.
        dataset: Evaluation dataset (e.g. Folds 2-5).
        subtractor: SpectralSubtractor instance with frozen hyperparameters.
        noise_types: List of noise types ('white', 'pink').
        snr_levels_db: List of SNR levels in dB ([20, 10, 0]).
        seed: Base random seed.

    Returns:
        df_summary: Aggregated metrics across all conditions.
        df_detailed: Detailed per-sample predictions, confidences, and SNR values.
    """
    summary_rows = []
    detailed_rows = []

    # 1. Clean reference
    clean_summary, df_clean = evaluate_clean_condition(classifier, dataset)
    summary_rows.append(clean_summary)
    detailed_rows.extend(df_clean.to_dict("records"))

    # Pre-load clean audio into memory for fast batch testing
    cached_items = [dataset[i] for i in range(len(dataset))]

    for noise_type in noise_types:
        for snr_db in snr_levels_db:
            print(f"\n--- Testing Condition: {noise_type.capitalize()} Noise @ {snr_db} dB ---")

            noisy_audios = []
            denoised_audios = []
            y_trues = []
            noisy_snrs = []
            denoised_snrs = []
            noisy_segsnrs = []
            denoised_segsnrs = []

            for idx, (clean_audio, target, cat, meta) in enumerate(cached_items):
                sample_seed = seed + idx * 1000
                noisy, noise_ref, clean_scaled = add_noise(
                    clean_audio,
                    noise_type=noise_type,
                    snr_db=snr_db,
                    seed=sample_seed,
                )
                denoised = subtractor.denoise(noisy, noise_ref)

                noisy_audios.append(noisy)
                denoised_audios.append(denoised)
                y_trues.append(target)

                # Quality metrics computed against clean_scaled
                noisy_snrs.append(compute_snr(clean_scaled, noisy))
                denoised_snrs.append(compute_snr(clean_scaled, denoised))
                noisy_segsnrs.append(compute_segmental_snr(clean_scaled, noisy))
                denoised_segsnrs.append(compute_segmental_snr(clean_scaled, denoised))

            # --- Evaluate Condition 2: Noisy ---
            noisy_preds, noisy_probs = classifier.predict(noisy_audios)
            acc_noisy = accuracy_score(y_trues, noisy_preds)
            f1_noisy = f1_score(y_trues, noisy_preds, average="macro", zero_division=0)

            summary_rows.append({
                "condition": "noisy",
                "noise_type": noise_type,
                "snr_db": snr_db,
                "accuracy": float(acc_noisy),
                "macro_f1": float(f1_noisy),
                "mean_snr": float(np.mean(noisy_snrs)),
                "mean_segsnr": float(np.mean(noisy_segsnrs)),
            })

            # Record detailed noisy
            for idx, (clean_audio, target, cat, meta) in enumerate(cached_items):
                rec = dict(meta)
                rec.update({
                    "condition": "noisy",
                    "noise_type": noise_type,
                    "target_snr_db": snr_db,
                    "y_true": target,
                    "y_pred": int(noisy_preds[idx]),
                    "correct": bool(target == noisy_preds[idx]),
                    "confidence": float(np.max(noisy_probs[idx])),
                    "snr": noisy_snrs[idx],
                    "segsnr": noisy_segsnrs[idx],
                })
                detailed_rows.append(rec)

            # --- Evaluate Condition 3: Denoised (Spectral Subtraction) ---
            denoised_preds, denoised_probs = classifier.predict(denoised_audios)
            acc_denoised = accuracy_score(y_trues, denoised_preds)
            f1_denoised = f1_score(y_trues, denoised_preds, average="macro", zero_division=0)

            summary_rows.append({
                "condition": "denoised",
                "noise_type": noise_type,
                "snr_db": snr_db,
                "accuracy": float(acc_denoised),
                "macro_f1": float(f1_denoised),
                "mean_snr": float(np.mean(denoised_snrs)),
                "mean_segsnr": float(np.mean(denoised_segsnrs)),
            })

            # Record detailed denoised
            for idx, (clean_audio, target, cat, meta) in enumerate(cached_items):
                rec = dict(meta)
                rec.update({
                    "condition": "denoised",
                    "noise_type": noise_type,
                    "target_snr_db": snr_db,
                    "y_true": target,
                    "y_pred": int(denoised_preds[idx]),
                    "correct": bool(target == denoised_preds[idx]),
                    "confidence": float(np.max(denoised_probs[idx])),
                    "snr": denoised_snrs[idx],
                    "segsnr": denoised_segsnrs[idx],
                })
                detailed_rows.append(rec)

            print(f"Results for {noise_type} @ {snr_db} dB:")
            print(f"  Noisy:    Accuracy = {acc_noisy * 100:.2f}%, Macro-F1 = {f1_noisy:.4f}, SNR = {np.mean(noisy_snrs):.2f} dB")
            print(f"  Denoised: Accuracy = {acc_denoised * 100:.2f}%, Macro-F1 = {f1_denoised:.4f}, SNR = {np.mean(denoised_snrs):.2f} dB (Gain: {np.mean(denoised_snrs) - np.mean(noisy_snrs):+.2f} dB)")

    df_summary = pd.DataFrame(summary_rows)
    df_detailed = pd.DataFrame(detailed_rows)
    return df_summary, df_detailed
