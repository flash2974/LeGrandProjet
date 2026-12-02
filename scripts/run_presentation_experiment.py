"""Resumable development selection and final held-out evaluation for the talk.

Four configurations, fixed before evaluation: alpha in {1, 2}, beta in {.02, .05},
power subtraction. Select on 100 balanced fold-1 clips, then evaluate all 1600
fold-2..5 clips. Checkpoint every 100 test clips without changing sample seeds.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from clap_spectral_robustness.audio.spectral_sub import SpectralSubtractor
from clap_spectral_robustness.data.dataset import ESC50Dataset
from clap_spectral_robustness.data.prompts import ESC50_CLASSES
from clap_spectral_robustness.experiment.runner import run_full_benchmark
from clap_spectral_robustness.experiment.tune import run_dev_grid_search
from clap_spectral_robustness.model.clap_classifier import ClapZeroShotClassifier


class DatasetSlice:
    def __init__(self, dataset, start, stop):
        self.dataset, self.start, self.stop = dataset, start, stop

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.dataset[self.start + index]


def prepare_data(root):
    base = 'https://raw.githubusercontent.com/karolpiczak/ESC-50/master/'
    (root / 'meta').mkdir(parents=True, exist_ok=True)
    (root / 'audio').mkdir(exist_ok=True)
    metadata = root / 'meta/esc50.csv'
    if not metadata.exists():
        urllib.request.urlretrieve(base + 'meta/esc50.csv', metadata)
    rows = list(csv.DictReader(metadata.open()))

    def download(row):
        target = root / 'audio' / row['filename']
        if target.exists() and target.stat().st_size > 44:
            return
        for attempt in range(4):
            try:
                with urllib.request.urlopen(base + 'audio/' + row['filename'], timeout=60) as source:
                    contents = source.read()
                if not contents.startswith(b'RIFF') or len(contents) < 44:
                    raise ValueError('Invalid WAV download')
                temporary = target.with_suffix('.wav.part')
                temporary.write_bytes(contents)
                temporary.replace(target)
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)

    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(download, row) for row in rows]
        for count, future in enumerate(as_completed(futures), 1):
            future.result()
            if count % 100 == 0:
                print(f'DATA {count}/{len(rows)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--chunk-size', type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    np.random.seed(42)
    out = Path('outputs/final_evaluation')
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    planned = dict(dev_folds=[1], eval_folds=[2, 3, 4, 5], dev_samples_per_class=2,
                   alphas=[1., 2.], betas=[.02, .05], domains=['power'], seed=42,
                   noise_types=['white', 'pink'], snr_levels_db=[20., 10., 0.],
                   chunk_size=args.chunk_size, model_name='laion/clap-htsat-unfused',
                   noise_protocol='independent_seedsequence_streams_v1')
    plan_path = out / 'predeclared_protocol.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == planned, 'Protocol changed since run started'
    else:
        plan_path.write_text(json.dumps(planned, indent=2)+'\n')
    root = Path('data/ESC-50')
    prepare_data(root)
    print('DATA COMPLETE', flush=True)
    classifier = ClapZeroShotClassifier(class_names=ESC50_CLASSES, batch_size=args.batch_size)
    config_path = out / 'best_denoising_config.json'
    if not config_path.exists():
        dev = ESC50Dataset(root, folds=[1], samples_per_class=2, seed=42)
        print(f'DEV START {len(dev)} clips', flush=True)
        result = run_dev_grid_search(classifier, dev, alphas=planned['alphas'],
                                    betas=planned['betas'], domains=planned['domains'])
        result.to_csv(out / 'dev_tuning_results.csv', index=False)
        ranked = (result[result.domain != 'none (noisy baseline)']
                  .groupby(['alpha', 'beta', 'domain'], as_index=False)[['accuracy', 'macro_f1']]
                  .mean().sort_values(['accuracy', 'alpha', 'beta', 'domain'],
                                     ascending=[False, True, True, True]))
        ranked.to_csv(out / 'dev_configuration_ranking.csv', index=False)
        best = ranked.iloc[0]
        config = dict(alpha=float(best.alpha), beta=float(best.beta), domain=best.domain,
                      dev_folds=[1], model_name=classifier.model_name, seed=42,
                      selection_metric='mean_accuracy_across_six_conditions', samples_per_class=2,
                      tie_break='ascending alpha, beta, domain',
                      dev_filenames=[row['filename'] for row in dev.metadata])
        config_path.write_text(json.dumps(config, indent=2)+'\n')
    config = json.loads(config_path.read_text())
    print('FROZEN CONFIG', json.dumps(config), flush=True)
    test = ESC50Dataset(root, folds=[2, 3, 4, 5])
    assert len(test) == 1600
    assert not set(config['dev_filenames']) & {row['filename'] for row in test.metadata}
    development_sources = {row['src_file'] for row in ESC50Dataset(root, folds=[1]).metadata}
    assert not development_sources & {row['src_file'] for row in test.metadata}
    subtractor = SpectralSubtractor(alpha=config['alpha'], beta=config['beta'],
                                   subtraction_domain=config['domain'])
    checkpoints = out / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    for start in range(0, len(test), args.chunk_size):
        stop = min(start + args.chunk_size, len(test))
        destination = checkpoints / f'predictions_{start:04d}_{stop:04d}.csv'
        if destination.exists():
            existing = pd.read_csv(destination)
            assert len(existing) == (stop-start)*13
            print(f'RESUMED {stop}/1600', flush=True)
            continue
        print(f'EVAL START {start}:{stop}/1600', flush=True)
        _, details = run_full_benchmark(classifier, DatasetSlice(test, start, stop),
                                        subtractor, seed=42+start*1000)
        temporary = destination.with_suffix('.csv.part')
        details.to_csv(temporary, index=False)
        temporary.replace(destination)
        print(f'EVAL SAVED {stop}/1600 elapsed {time.time()-started:.1f}s', flush=True)
    detailed = pd.concat([pd.read_csv(p) for p in sorted(checkpoints.glob('predictions_*.csv'))], ignore_index=True)
    assert len(detailed) == 20800 and detailed.filename.nunique() == 1600
    summaries = []
    for (condition, noise, snr), group in detailed.groupby(['condition', 'noise_type', 'target_snr_db']):
        assert len(group) == 1600
        summaries.append(dict(condition=condition, noise_type=noise, snr_db=snr,
                              accuracy=accuracy_score(group.y_true, group.y_pred),
                              macro_f1=f1_score(group.y_true, group.y_pred, average='macro', zero_division=0),
                              mean_snr=group.snr.mean(), mean_segsnr=group.segsnr.mean()))
    summary = pd.DataFrame(summaries)
    detailed.to_csv(out / 'detailed_predictions.csv', index=False)
    summary.to_csv(out / 'summary_metrics.csv', index=False)
    from huggingface_hub import try_to_load_from_cache
    cached_config = try_to_load_from_cache(classifier.model_name, 'config.json')
    final_config = dict(protocol=planned, selected_configuration=config,
                        model_revision=Path(cached_config).parent.name, device=classifier.device,
                        prompt_template=classifier.prompt_template, class_names=classifier.class_names,
                        packages={name: version(name) for name in ['torch','transformers','numpy','scipy','soundfile']},
                        audio_sha256={row['filename']:hashlib.sha256((root/'audio'/row['filename']).read_bytes()).hexdigest()
                                      for row in test.metadata}, elapsed_seconds=time.time()-started)
    (out / 'experiment_config.json').write_text(json.dumps(final_config, indent=2)+'\n')
    print('FINAL EVALUATION COMPLETE', flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
