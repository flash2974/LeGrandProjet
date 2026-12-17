"""Run clips through noise, denoisers and CLAP.

Signal processing and log-mel extraction run in worker processes, CLAP in the main one.
Tables are tidy: one row per prediction.
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from .clap import log_mel
from .denoise import apply_gain, decompose_gain, denoise, oracle_gain, posterior_snr
from .esc50 import load_audio
from .metrics import log_mel_distance_db, snr_db
from .noise import clip_seed, mix
from .protocol import CLASSIC, CONDITIONS, DATA_DIR, DEV_SEED, FAMILIES, GRID, NOISES


def clip_versions(clip, seeds, methods, diagnostics):
    """The original clip, then every (seed, condition, method) version of it, as CLAP inputs.

    `methods` maps each condition to {name: denoiser}. `diagnostics` adds the oracle gain and
    splits what the classic settings do, including the same mixture peak scale c:
      "<name>_signal"    c G clean          only the damage done to the sound itself
      "<name>_residual"  clean + c G noise  only the noise left behind
    Components must not be peak-normalised independently.
    """
    original = load_audio(DATA_DIR, clip.filename)
    rows, features = [dict(method="original")], [log_mel([original])]
    for seed in seeds:
        for noise_type, snr in CONDITIONS:
            noisy, reference, clean = mix(original, noise_type, snr, clip_seed(seed, clip.id))
            snr_post = posterior_snr(noisy, reference)
            gains = {name: method.gain(snr_post) for name, method in methods[noise_type, snr].items()}
            audios = {"noisy": noisy} | {name: apply_gain(gain, noisy) for name, gain in gains.items()}
            if diagnostics:
                audios["oracle"] = apply_gain(oracle_gain(noisy, clean), noisy)
                for name in CLASSIC:
                    signal, residual = decompose_gain(gains[name], noisy, clean)
                    audios[f"{name}_signal"] = signal
                    audios[f"{name}_residual"] = residual
            clean_mel, *mels = log_mel([clean, *audios.values()])
            features.append(np.stack(mels))
            rows += [dict(method=name, seed=seed, noise=noise_type, snr=snr,
                          snr_out=snr_db(clean, audio), mel_distance=log_mel_distance_db(clean_mel, mel))
                     for (name, audio), mel in zip(audios.items(), mels)]
    return rows, np.concatenate(features)


def use_one_thread():
    """Worker initializer. Importing this module first loads numpy and torch, so the limit applies to them."""
    threadpool_limits(1)


def parallel_map(function, items, workers, description):
    """Ordered parallel map that keeps few results waiting: one clip can weigh 70 MB of log-mels."""
    # "spawn": forking after CUDA and its threads have started can deadlock.
    with ProcessPoolExecutor(workers, get_context("spawn"), use_one_thread) as pool:
        pending = deque()
        for item in tqdm(items, desc=description, mininterval=10):
            pending.append(pool.submit(function, item))
            if len(pending) > workers + 4:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def run(classifier, clips, seeds, methods, diagnostics=False, workers=10, description=None):
    function = partial(clip_versions, seeds=seeds, methods=methods, diagnostics=diagnostics)
    tables = []
    for clip, (rows, features) in zip(clips, parallel_map(function, clips, workers, description)):
        embeddings = classifier.embed(features)
        prediction, confidence = classifier.classify(embeddings)
        tables.append(pd.DataFrame(rows).assign(
            filename=clip.filename, target=clip.target, source=clip.source,
            prediction=prediction, confidence=confidence,
            similarity_to_original=(embeddings @ embeddings[0]).cpu().numpy()))
    return pd.concat(tables, ignore_index=True)


def tune(classifier, clips, **options):
    """Score every grid setting in every condition. Returns the scores and the selected settings."""
    grid = {f"{family}/{i}": method for family, methods in GRID.items() for i, method in enumerate(methods)}
    table = run(classifier, clips, [DEV_SEED], dict.fromkeys(CONDITIONS, grid), description="tune", **options)
    table["accuracy"] = table.prediction == table.target
    scores = (table[table.method != "original"]
              .groupby(["method", "noise", "snr"], sort=False)[["accuracy", "snr_out"]].mean().reset_index())

    selected = {}
    for family, methods in GRID.items():
        # Columns in grid order, so that idxmax breaks ties in favour of the first setting.
        accuracy = scores.pivot(index=["noise", "snr"], columns="method", values="accuracy")
        accuracy = accuracy[[f"{family}/{i}" for i in range(len(methods))]]
        selected[family] = asdict(grid[accuracy.mean().idxmax()])
        selected[f"{family}_per_condition"] = {
            f"{noise}_{snr}": asdict(grid[accuracy.loc[noise, snr].idxmax()]) for noise, snr in CONDITIONS}

    settings = pd.DataFrame([dict(method=name, family=name.split("/")[0], **asdict(m)) for name, m in grid.items()])
    return scores.merge(settings, on="method", how="left"), selected


def methods_from(selected):
    """Denoisers to run on the test folds, for each condition."""
    return {
        (noise, snr): {
            **{name: family(**selected[name]) for name, family in FAMILIES.items()},
            **{f"{name}_per_condition": family(**selected[f"{name}_per_condition"][f"{noise}_{snr}"])
               for name, family in FAMILIES.items()},
            **CLASSIC,
        }
        for noise, snr in CONDITIONS
    }


def noise_only_versions(clip, methods):
    """The 0 dB noise of a clip, without the clip, before and after denoising."""
    original = load_audio(DATA_DIR, clip.filename)
    rows, audios = [], []
    for noise_type in NOISES:
        noisy, reference, clean = mix(original, noise_type, 0, clip_seed(DEV_SEED, clip.id))
        noise = noisy - clean
        audios += [noise, *(denoise(noise, reference, method) for method in methods.values())]
        rows += [dict(noise=noise_type, method=name) for name in ("noisy", *methods)]
    return rows, log_mel(audios)


def probe_noise(classifier, clips, selected, workers):
    """What does CLAP hear when there is nothing but noise, or nothing but denoised noise?"""
    tuned = {name: family(**selected[name]) for name, family in FAMILIES.items()}
    function = partial(noise_only_versions, methods=tuned | CLASSIC)
    tables = []
    for rows, features in parallel_map(function, clips, workers, "probe"):
        prediction, confidence = classifier.classify(classifier.embed(features))
        tables.append(pd.DataFrame(rows).assign(prediction=prediction, confidence=confidence))
    return pd.concat(tables, ignore_index=True)
