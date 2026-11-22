"""Publication-quality plots for CLAP noise robustness and spectral denoising evaluation.

Generates:
- Accuracy & Macro-F1 vs SNR curves (Clean vs Noisy vs Denoised)
- Objective audio quality gain (Delta SNR & SegSNR)
- Taxonomy & category breakdown (vulnerability to noise vs restoration benefit)
- Confusion matrix comparisons
"""

from pathlib import Path
from typing import Dict, List, Optional, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from ..data.prompts import ESC50_CLASSES, TAXONOMY


def plot_accuracy_and_f1_vs_snr(
    df_summary: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot Accuracy and Macro-F1 as a function of SNR for White and Pink noise conditions."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # Extract clean baseline
    clean_row = df_summary[df_summary["condition"] == "clean"]
    clean_acc = clean_row["accuracy"].values[0] * 100 if len(clean_row) > 0 else None
    clean_f1 = clean_row["macro_f1"].values[0] if len(clean_row) > 0 else None

    # Filter degraded/restored
    df_eval = df_summary[df_summary["condition"] != "clean"].copy()
    df_eval["acc_pct"] = df_eval["accuracy"] * 100

    snr_order = [20.0, 10.0, 0.0]
    palette = {
        ("white", "noisy"): "#e74c3c",
        ("white", "denoised"): "#27ae60",
        ("pink", "noisy"): "#d35400",
        ("pink", "denoised"): "#2980b9",
    }

    # Left plot: Accuracy
    ax = axes[0]
    if clean_acc is not None:
        ax.axhline(clean_acc, color="#2c3e50", linestyle="--", linewidth=1.8, label=f"Clean Audio ({clean_acc:.1f}%)")

    for noise in ["white", "pink"]:
        for cond, marker, ls in [("noisy", "o", ":"), ("denoised", "s", "-")]:
            sub = df_eval[(df_eval["noise_type"] == noise) & (df_eval["condition"] == cond)]
            if len(sub) > 0:
                sub = sub.sort_values("snr_db", ascending=False)
                label = f"{noise.capitalize()} ({cond.capitalize()})"
                color = palette.get((noise, cond), "#333333")
                ax.plot(sub["snr_db"], sub["acc_pct"], marker=marker, linestyle=ls, linewidth=2, markersize=8, color=color, label=label)

    ax.set_title("CLAP Zero-Shot Accuracy vs. SNR", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Signal-to-Noise Ratio (dB)", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_xticks(snr_order)
    ax.set_xticklabels(["20 dB", "10 dB", "0 dB"])
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=10)

    # Right plot: Macro-F1
    ax = axes[1]
    if clean_f1 is not None:
        ax.axhline(clean_f1, color="#2c3e50", linestyle="--", linewidth=1.8, label=f"Clean Audio ({clean_f1:.3f})")

    for noise in ["white", "pink"]:
        for cond, marker, ls in [("noisy", "o", ":"), ("denoised", "s", "-")]:
            sub = df_eval[(df_eval["noise_type"] == noise) & (df_eval["condition"] == cond)]
            if len(sub) > 0:
                sub = sub.sort_values("snr_db", ascending=False)
                label = f"{noise.capitalize()} ({cond.capitalize()})"
                color = palette.get((noise, cond), "#333333")
                ax.plot(sub["snr_db"], sub["macro_f1"], marker=marker, linestyle=ls, linewidth=2, markersize=8, color=color, label=label)

    ax.set_title("CLAP Macro-F1 vs. SNR", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Signal-to-Noise Ratio (dB)", fontsize=11)
    ax.set_ylabel("Macro-F1 Score", fontsize=11)
    ax.set_xticks(snr_order)
    ax.set_xticklabels(["20 dB", "10 dB", "0 dB"])
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=10)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    return fig


def plot_snr_gain_summary(
    df_summary: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot SNR and SegSNR restoration gains achieved by spectral subtraction."""
    df_eval = df_summary[df_summary["condition"] != "clean"].copy()
    if len(df_eval) == 0:
        return plt.figure()

    # Pivot to compare noisy vs denoised SNR
    piv_snr = df_eval.pivot(index=["noise_type", "snr_db"], columns="condition", values="mean_snr").reset_index()
    piv_snr["snr_gain"] = piv_snr["denoised"] - piv_snr["noisy"]

    piv_segsnr = df_eval.pivot(index=["noise_type", "snr_db"], columns="condition", values="mean_segsnr").reset_index()
    piv_segsnr["segsnr_gain"] = piv_segsnr["denoised"] - piv_segsnr["noisy"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)

    # Plot Delta SNR
    sns.barplot(
        data=piv_snr,
        x="snr_db",
        y="snr_gain",
        hue="noise_type",
        ax=axes[0],
        palette={"white": "#3498db", "pink": "#e67e22"},
    )
    axes[0].set_title("Global SNR Improvement (Δ SNR)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Target Input SNR (dB)", fontsize=10)
    axes[0].set_ylabel("Average SNR Gain (dB)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.4, axis="y")

    # Plot Delta SegSNR
    sns.barplot(
        data=piv_segsnr,
        x="snr_db",
        y="segsnr_gain",
        hue="noise_type",
        ax=axes[1],
        palette={"white": "#3498db", "pink": "#e67e22"},
    )
    axes[1].set_title("Segmental SNR Improvement (Δ SegSNR)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Target Input SNR (dB)", fontsize=10)
    axes[1].set_ylabel("Average SegSNR Gain (dB)", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.4, axis="y")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    return fig


def plot_taxonomy_performance(
    df_detailed: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Compare CLAP accuracy across audio taxonomies (Animals, Nature, Human, Domestic, Urban)."""
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)

    # Calculate accuracy per taxonomy & condition
    acc_by_tax = (
        df_detailed.groupby(["taxonomy", "condition"])["correct"]
        .mean()
        .reset_index()
    )
    acc_by_tax["accuracy_pct"] = acc_by_tax["correct"] * 100

    order = list(TAXONOMY.keys())
    palette = {"clean": "#2ecc71", "noisy": "#e74c3c", "denoised": "#3498db"}

    sns.barplot(
        data=acc_by_tax,
        x="taxonomy",
        y="accuracy_pct",
        hue="condition",
        order=order,
        palette=palette,
        ax=ax,
    )

    ax.set_title("Classification Accuracy across Acoustic Categories", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Acoustic Domain Taxonomy", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    plt.xticks(rotation=15, ha="right")
    plt.legend(title="Condition", frameon=True)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    return fig


def plot_confusion_matrix_heatmap(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str] = ESC50_CLASSES,
    title: str = "Confusion Matrix",
    save_path: Optional[Union[str, Path]] = None,
    max_classes: int = 15,
) -> plt.Figure:
    """Plot confusion matrix heatmap (can focus on subset of classes for visual clarity)."""
    # If too many classes, focus on top classes present in y_true
    unique_classes = sorted(list(set(y_true)))[:max_classes]
    filtered_indices = [i for i, y in enumerate(y_true) if y in unique_classes]

    sub_true = [y_true[i] for i in filtered_indices]
    sub_pred = [y_pred[i] for i in filtered_indices]
    labels = [class_names[c].replace("_", " ") for c in unique_classes]

    cm = confusion_matrix(sub_true, sub_pred, labels=unique_classes, normalize="true")

    fig, ax = plt.subplots(figsize=(9, 8), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Normalized Recall"},
        ax=ax,
    )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Class", fontsize=10)
    ax.set_ylabel("Ground Truth Class", fontsize=10)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    return fig
