"""Figures of the report, drawn from the tables in results/."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import tuning_gains
from .clap import log_mel
from .denoise import denoise
from .esc50 import CLASSES, load_audio, load_clips
from .noise import clip_seed, mix
from .protocol import CLASSIC, CONDITIONS, DATA_DIR, FAMILIES, TEST_FOLDS, TEST_SEEDS

OUTPUT = Path("report/figures")
COLUMN, PAGE = 3.35, 7.0  # widths in inches
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
# Recognised again, sucked into "helicopter", mistaken for fire: the same outcome for all five seeds.
EXAMPLES = [("3-119120-A-48.wav", "white", 0), ("3-259622-A-44.wav", "white", 0), ("3-94342-A-25.wav", "pink", 0)]
NOISE_NAMES = {"white": "blanc", "pink": "rose"}
STYLE = {  # hollow markers are the classic settings
    "noisy": dict(label="son bruité", marker="o", color=MUTED, markerfacecolor="white"),
    "subtraction": dict(label="soustraction réglée", marker="s", color=BLUE),
    "wiener": dict(label="Wiener réglé", marker="D", color=ORANGE),
    "subtraction_classic": dict(label="soustraction classique", marker="s", color=BLUE, markerfacecolor="white"),
    "wiener_classic": dict(label="Wiener classique", marker="D", color=ORANGE, markerfacecolor="white"),
}

plt.rcParams.update({
    "font.family": ["CMU Sans Serif", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8,
    "axes.unicode_minus": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.4, "lines.markersize": 4.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def french(value, pattern="g"):
    # The nudge makes 2.75 round to 2.8, as in the text of the report, whatever its binary expansion.
    return format(value + 1e-9 * np.sign(value), pattern).replace(".", ",").replace("-", "\N{MINUS SIGN}")


def tuning(gains):
    """Development gain of every setting, then the same settings seen through their SNR."""
    figure, axes = plt.subplots(1, 3, figsize=(PAGE, 1.95), layout="constrained", width_ratios=[1.15, 1.15, 1])
    panels = [("subtraction", "alpha", "(a) soustraction spectrale", "sur-soustraction α"),
              ("wiener", "eta", "(b) filtre de Wiener", "lissage η")]
    for axis, (family, parameter, title, label) in zip(axes, panels):
        gain = gains[gains.family == family].pivot(index=parameter, columns="beta", values="gain")
        axis.imshow(gain, cmap="RdBu", vmin=-7, vmax=7, aspect="auto")
        best = np.unravel_index(gain.to_numpy().argmax(), gain.shape)
        for (i, j), value in np.ndenumerate(gain.to_numpy()):
            axis.text(j, i, french(value, "+.1f"), ha="center", va="center", fontsize=6.5,
                      color="white" if abs(value) > 4.5 else INK)
        axis.add_patch(plt.Rectangle((best[1] - 0.5, best[0] - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.5))
        axis.set(title=title, xlabel="plancher β", ylabel=label,
                 xticks=range(gain.shape[1]), xticklabels=map(french, gain.columns),
                 yticks=range(gain.shape[0]), yticklabels=map(french, gain.index))
        axis.grid(False)
        axis.tick_params(length=0)

    axis = axes[2]
    axis.axhline(0, color=INK, linewidth=0.8)
    for family, label, colour, marker in (("subtraction", "soustraction", BLUE, "s"), ("wiener", "Wiener", ORANGE, "D")):
        points = gains[gains.family == family]
        axis.plot(points.snr_gain, points.gain, marker, color=colour, label=label, markersize=4,
                  markeredgecolor="white", markeredgewidth=0.5)
    axis.xaxis.set_major_formatter(lambda value, _: french(value))
    axis.yaxis.set_major_formatter(lambda value, _: french(value))
    axis.set(title="(c) les 56 réglages", xlabel="gain de SNR (dB)", ylabel="gain d’exactitude (points)")
    axis.legend(loc="lower left", handletextpad=0.1)
    return figure


def test_gains(comparisons, seeds):
    """Gain of each denoiser on the test folds; the small dots are the five noise seeds."""
    figure, axis = plt.subplots(figsize=(COLUMN, 3.5), layout="constrained")
    axis.axvline(0, color=INK, linewidth=0.8)
    rows = np.arange(len(CONDITIONS))[::-1]
    for method, offset in zip((*FAMILIES, *CLASSIC), (0.3, 0.1, -0.1, -0.3)):
        points = comparisons[(comparisons.method == method) & (comparisons.baseline == "noisy")]
        points = points.set_index(["noise", "snr"]).loc[list(CONDITIONS)]
        axis.errorbar(points.delta, rows + offset, xerr=[points.delta - points.low, points.high - points.delta],
                      **STYLE[method], linestyle="none", elinewidth=1.1, zorder=3)
        per_seed = seeds[(seeds.method == method) & (seeds.baseline == "noisy")].set_index(["noise", "snr"])
        for row, condition in zip(rows, CONDITIONS):
            deltas = per_seed.loc[[condition]].delta
            axis.plot(deltas, np.full(len(deltas), row + offset - 0.085), ".", color=MUTED, markersize=2)
    for row in rows[:-1]:
        axis.axhline(row - 0.5, color=GRID, linewidth=0.6)
    axis.set(yticks=rows, yticklabels=[f"{NOISE_NAMES[noise]}\n{snr} dB" for noise, snr in CONDITIONS],
             xlabel="gain d’exactitude par rapport au son bruité (points)")
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)
    figure.legend(loc="outside lower center", ncols=2)
    return figure


def decomposition(summary):
    """Accuracy when only one of the two side effects of the classic settings is kept."""
    parts = {"noisy": STYLE["noisy"],
             "{}": dict(label="son débruité", marker="o", color=INK),
             "{}_signal": dict(label="signal abîmé seul", marker="^", color=AQUA),
             "{}_residual": dict(label="bruit résiduel seul", marker="v", color=VIOLET)}
    shown = [(noise, snr) for noise, snr in CONDITIONS if snr < 20]  # at 20 dB all the points overlap
    original = 100 * summary.loc[summary.method == "original", "accuracy"].item()
    accuracy = 100 * summary[summary.method != "original"].set_index(["method", "noise", "snr"]).accuracy
    figure, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.1), sharey=True, sharex=True, layout="constrained")
    rows = np.arange(len(shown))[::-1]
    for axis, (method, title) in zip(axes, (("subtraction_classic", "soustraction classique"),
                                            ("wiener_classic", "Wiener classique"))):
        axis.axvline(original, color=INK, linewidth=0.8, linestyle=":")
        for name, style in parts.items():
            axis.plot([accuracy[name.format(method), noise, snr] for noise, snr in shown], rows,
                      linestyle="none", **style)
        axis.set(title=title, xlabel="exactitude (%)", yticks=rows,
                 yticklabels=[f"{NOISE_NAMES[noise]}, {snr} dB" for noise, snr in shown])
        axis.margins(y=0.15)
        axis.tick_params(axis="y", length=0)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, handletextpad=0.1)
    return figure


def prediction_shifts(classes):
    """Labels CLAP over-uses at 0 dB: number of predictions divided by the true number of clips."""
    at_0_db = classes[classes.snr == 0].groupby(["category", "method"]).prediction_ratio.mean().unstack()
    shown = at_0_db[["noisy", "subtraction_classic", "wiener_classic"]].max(axis=1).nlargest(5).index[::-1]
    figure, axis = plt.subplots(figsize=(COLUMN, 2.2), layout="constrained")
    axis.axvline(1, color=INK, linewidth=0.8)
    for method, style in STYLE.items():
        axis.plot(at_0_db.loc[shown, method], range(len(shown)), linestyle="none", **style)
    axis.set(ylim=(-0.5, len(shown) - 0.5), yticks=range(len(shown)), yticklabels=[name.replace("_", " ") for name in shown],
             xlabel="prédictions de la classe / sons réels de la classe")
    axis.tick_params(axis="y", length=0)
    figure.legend(loc="outside lower center", ncols=2, handletextpad=0.1)
    return figure


def examples(predictions, selected):
    """CLAP's own view of three clips, with the label it gives to each version."""
    clips = {clip.filename: clip for clip in load_clips(DATA_DIR, TEST_FOLDS)}
    columns = {"original": "original", "noisy": "bruité", "subtraction_classic": "soustraction classique",
               "subtraction": "soustraction réglée"}
    methods = CLASSIC | {name: family(**selected[name]) for name, family in FAMILIES.items()}
    seed = TEST_SEEDS[0]
    figure, axes = plt.subplots(len(EXAMPLES), len(columns), figsize=(PAGE, 1.25 * len(EXAMPLES) + 0.3),
                                sharex=True, sharey=True, layout="constrained")
    for row, (filename, noise, snr) in zip(axes, EXAMPLES):
        clip = clips[filename]
        noisy, reference, clean = mix(load_audio(DATA_DIR, filename), noise, snr, clip_seed(seed, clip.id))
        versions = {"original": clean, "noisy": noisy}
        versions |= {name: denoise(noisy, reference, methods[name]) for name in ("subtraction_classic", "subtraction")}
        mels = log_mel(list(versions.values()))[:, 0, :500]  # CLAP repeats the 5 s clip twice
        labels = predictions[(predictions.filename == filename) & (
            (predictions.method == "original") | ((predictions.noise == noise) & (predictions.snr == snr)
                                                  & (predictions.seed == seed)))].set_index("method").prediction
        for axis, name, mel in zip(row, columns, mels):
            axis.imshow(mel.T, origin="lower", aspect="auto", extent=(0, 5, 0, 64), cmap="magma",
                        vmin=mels.max() - 60, vmax=mels.max())
            axis.set_title(f"→ {CLASSES[labels[name]].replace('_', ' ')}", fontsize=7.5,
                           fontweight="bold" if labels[name] == clip.target else "normal")
            axis.grid(False)
        row[0].set_ylabel(f"{CLASSES[clip.target].replace('_', ' ')}\n{NOISE_NAMES[noise]}, {snr} dB\nbande mel", fontsize=7.5)
    for axis, title in zip(axes[0], columns.values()):
        axis.annotate(title, (0.5, 1.22), xycoords="axes fraction", ha="center", fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("temps (s)")
    return figure


def draw_all(results):
    tables = {name: pd.read_csv(results / f"{name}.csv")
              for name in ("tuning", "summary", "comparisons", "seeds", "classes")}
    selected = json.loads((results / "selected.json").read_text())
    drawn = {
        "tuning": tuning(tuning_gains(tables["tuning"])),
        "gains": test_gains(tables["comparisons"], tables["seeds"]),
        "decomposition": decomposition(tables["summary"]),
        "shifts": prediction_shifts(tables["classes"]),
        "examples": examples(pd.read_csv(results / "predictions.csv.gz"), selected),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, figure in drawn.items():
        figure.savefig(OUTPUT / f"{name}.pdf", dpi=200, metadata={"CreationDate": None})
