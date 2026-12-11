"""Command line: uv run python -m clap_spectral_robustness STEP [STEP ...]"""

import argparse
import json
from importlib.metadata import version

from .protocol import DATA_DIR, DEV_FOLDS, DEV_SEED, MODEL_NAME, PROMPT, RESULTS_DIR, TEST_FOLDS, TEST_SEEDS

SELECTED = RESULTS_DIR / "selected.json"
TALK_SUMMARY = "outputs/final_evaluation/summary_metrics.csv"


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n")


def download(workers):
    from .esc50 import download

    download(DATA_DIR)


def tune(workers):
    from . import esc50, experiment
    from .clap import ZeroShotClassifier

    clips = esc50.load_clips(DATA_DIR, DEV_FOLDS)
    scores, selected = experiment.tune(ZeroShotClassifier(), clips, workers=workers)
    scores.to_csv(RESULTS_DIR / "tuning.csv", index=False, float_format="%.5f")
    write_json(SELECTED, selected)
    print(json.dumps(selected, indent=2))


def evaluate(workers):
    from . import esc50, experiment
    from .clap import ZeroShotClassifier

    clips = esc50.load_clips(DATA_DIR, TEST_FOLDS)
    methods = experiment.methods_from(json.loads(SELECTED.read_text()))
    table = experiment.run(ZeroShotClassifier(), clips, TEST_SEEDS, methods, diagnostics=True,
                           workers=workers, description="evaluate")
    table = table.round(dict(snr_out=2, mel_distance=2, confidence=3, similarity_to_original=3))
    table.to_csv(RESULTS_DIR / "predictions.csv.gz", index=False)
    write_json(RESULTS_DIR / "run.json", dict(
        model=MODEL_NAME, prompt=PROMPT, test_folds=TEST_FOLDS, test_seeds=TEST_SEEDS,
        dev_folds=DEV_FOLDS, dev_seed=DEV_SEED, clips=len(clips), predictions=len(table),
        packages={name: version(name) for name in ("torch", "transformers", "numpy", "scipy")}))


def probe(workers):
    from . import esc50, experiment
    from .clap import ZeroShotClassifier

    clips = esc50.load_clips(DATA_DIR, DEV_FOLDS)
    selected = json.loads(SELECTED.read_text())
    table = experiment.probe_noise(ZeroShotClassifier(), clips, selected, workers=workers)
    table.to_csv(RESULTS_DIR / "noise_only.csv.gz", index=False, float_format="%.4f")


def analyze(workers):
    from .analysis import analyze

    analyze(RESULTS_DIR, TALK_SUMMARY)


def figures(workers):
    from .figures import draw_all

    draw_all(RESULTS_DIR)


STEPS = {step.__name__: step for step in (download, tune, probe, evaluate, analyze, figures)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", nargs="+", choices=STEPS, help="steps to run, in the order given")
    parser.add_argument("--workers", type=int, default=10, help="signal processing processes")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    for step in args.steps:
        STEPS[step](args.workers)


if __name__ == "__main__":
    main()
