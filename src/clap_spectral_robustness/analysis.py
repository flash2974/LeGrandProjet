"""Turn the table of predictions into the numbers quoted in the report."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .esc50 import CLASSES
from .protocol import CLASSIC, CONDITIONS, FAMILIES

DRAWS = 10_000
CONDITION = ["noise", "snr"]
COMPARISONS = [  # (method, baseline)
    ("subtraction", "noisy"),
    ("wiener", "noisy"),
    ("subtraction_classic", "noisy"),
    ("wiener_classic", "noisy"),
    ("oracle", "noisy"),
    ("wiener", "subtraction"),
    ("subtraction_per_condition", "subtraction"),
    ("wiener_per_condition", "wiener"),
]


def summarise(table):
    """Scores of each method in each condition, averaged over noise seeds."""
    per_seed = table.groupby(["method", *CONDITION, "seed"], sort=False).apply(
        lambda g: pd.Series(dict(
            accuracy=g.correct.mean(),
            macro_f1=f1_score(g.target, g.prediction, average="macro", zero_division=0),
            snr_out=g.snr_out.mean(), mel_distance=g.mel_distance.mean(),
            similarity=g.similarity_to_original.mean())))
    by_method = per_seed.groupby(["method", *CONDITION], sort=False)
    return by_method.mean().assign(accuracy_seed_sd=by_method.accuracy.std()).reset_index()


def paired_difference(first, second, sources, rng):
    """Accuracy difference in points with a 95 % interval and a p-value.

    `first` and `second` hold one score per clip. Clips cut from the same recording are not
    independent, so the bootstrap draws recordings and the permutation test flips their signs.
    """
    by_source = pd.DataFrame(dict(total=100 * (first - second), n=1.0)).groupby(sources).sum()
    total, n = by_source.total.to_numpy(), by_source.n.to_numpy()
    draws = rng.integers(len(total), size=(DRAWS, len(total)))
    low, high = np.quantile(total[draws].sum(1) / n[draws].sum(1), [0.025, 0.975])
    signs = rng.choice([-1, 1], size=(DRAWS, len(total)))
    extreme = np.abs(signs @ total) >= abs(total.sum()) - 1e-9
    return dict(delta=total.sum() / n.sum(), low=low, high=high, p=(1 + extreme.sum()) / (1 + DRAWS))


def holm(p):
    """Holm's step-down adjustment for testing several conditions at once."""
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(adjusted, 1)[np.argsort(order)]


def compare(table):
    """Paired comparisons in each condition; also returns the difference seed by seed."""
    rng = np.random.default_rng(0)
    sources = table.drop_duplicates("filename").set_index("filename").source
    rows, seed_rows = [], []
    for first, second in COMPARISONS:
        block = []
        for noise, snr in CONDITIONS:
            at = table[(table.noise == noise) & (table.snr == snr)]
            scores = {name: at[at.method == name].pivot(index="filename", columns="seed", values="correct")
                      .astype(float) for name in (first, second)}
            difference = scores[first] - scores[second]
            per_seed = 100 * difference.mean()
            seed_rows += [dict(method=first, baseline=second, noise=noise, snr=snr, seed=seed, delta=delta)
                          for seed, delta in per_seed.items()]
            block.append(dict(
                method=first, baseline=second, noise=noise, snr=snr,
                **paired_difference(scores[first].mean(axis=1), scores[second].mean(axis=1),
                                    sources.loc[difference.index], rng),
                seed_sd=per_seed.std(), seed_min=per_seed.min(), seed_max=per_seed.max(),
                helped=(difference == 1).sum().mean(), hurt=(difference == -1).sum().mean()))
        block = pd.DataFrame(block)
        rows.append(block.assign(p_holm=holm(block.p)))
    return pd.concat(rows), pd.DataFrame(seed_rows)


def per_class(table):
    """Recall, precision and number of predictions per class, over all seeds, for each condition."""
    table = table[table.method.isin(("noisy", *FAMILIES, *CLASSIC, "oracle"))]
    rows = []
    for (method, noise, snr), g in table.groupby(["method", *CONDITION], sort=False):
        predicted = np.bincount(g.prediction, minlength=50)
        hits = np.bincount(g.target[g.correct], minlength=50)
        expected = np.bincount(g.target, minlength=50)
        rows.append(pd.DataFrame(dict(
            method=method, noise=noise, snr=snr, category=CLASSES, recall=hits / expected,
            precision=hits / np.maximum(predicted, 1), prediction_ratio=predicted / expected)))
    return pd.concat(rows)


def confusions(table, kept=("noisy", *FAMILIES, *CLASSIC)):
    """Share of the clips of one class given each wrong label, when it reaches 10 %."""
    errors = table[table.method.isin(kept) & ~table.correct]
    clips = table[table.method == "noisy"].groupby(CONDITION).size().iloc[0] / len(CLASSES)
    counts = errors.groupby(["method", *CONDITION, "target", "prediction"]).size().div(clips).rename("share")
    counts = counts.reset_index().sort_values("share", ascending=False)
    names = dict(enumerate(CLASSES))
    counts = counts[counts.share >= 0.1]
    return counts.assign(target=counts.target.map(names), prediction=counts.prediction.map(names))


def tuning_gains(scores):
    """Mean gain of every development setting over the noisy clips, in accuracy points and in dB."""
    noisy = scores[scores.method == "noisy"][["accuracy", "snr_out"]].mean()
    settings = scores[scores.method != "noisy"]
    gains = settings.groupby("method", sort=False)[["accuracy", "snr_out"]].mean() - noisy
    gains = gains.rename(columns=dict(accuracy="gain", snr_out="snr_gain")).assign(gain=lambda g: 100 * g.gain)
    return gains.join(settings.drop_duplicates("method").set_index("method")[["family", "alpha", "eta", "beta"]])


def tuning_picks(gains):
    """In each family, the setting CLAP prefers and the one with the best SNR."""
    picks = {}
    for family, settings in gains.groupby("family"):
        picks[family] = settings.loc[settings.gain.idxmax()]
        picks[f"{family}_max_snr"] = settings.loc[settings.snr_gain.idxmax()]
    return pd.DataFrame(picks).T.rename_axis("pick").reset_index()


def noise_only_shares(probe):
    """Labels given to noise alone, as shares of the clips, for each method."""
    shares = probe.groupby(["noise", "method"], sort=False).prediction.value_counts(normalize=True)
    shares = shares.rename("share").reset_index()
    return shares.assign(prediction=shares.prediction.map(dict(enumerate(CLASSES))))


def talk_comparison(table, talk_summary):
    """Classic subtraction, seed 42: accuracy shown in the talk and with the corrected pink reference."""
    now = table[(table.method == "subtraction_classic") & (table.seed == 42)].groupby(CONDITION).correct.mean()
    then = talk_summary[talk_summary.condition == "denoised"].set_index(["noise_type", "snr_db"]).accuracy
    return now.rename("report").reset_index().assign(talk=[then[key] for key in now.index])


def analyze(results, talk_summary):
    table = pd.read_csv(results / "predictions.csv.gz")
    table["correct"] = table.prediction == table.target
    original = table[table.method == "original"]
    degraded = table[table.method != "original"].astype({"snr": int, "seed": int})

    reference = dict(method="original", accuracy=original.correct.mean(),
                     macro_f1=f1_score(original.target, original.prediction, average="macro"))
    comparisons, seeds = compare(degraded)
    tables = dict(
        summary=pd.concat([pd.DataFrame([reference]), summarise(degraded)]),
        comparisons=comparisons,
        seeds=seeds,
        classes=per_class(degraded),
        confusions=confusions(degraded),
        noise_only_shares=noise_only_shares(pd.read_csv(results / "noise_only.csv.gz")),
        tuning_picks=tuning_picks(tuning_gains(pd.read_csv(results / "tuning.csv"))),
        talk=talk_comparison(degraded, pd.read_csv(talk_summary)),
    )
    for name, content in tables.items():
        content.to_csv(results / f"{name}.csv", index=False, float_format="%.5f")
    print(comparisons.round(2).to_string(index=False))
