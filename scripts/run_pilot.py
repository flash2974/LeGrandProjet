"""Small, balanced fold-1 CLAP pilot; never uses the final evaluation folds.

Downloads only the selected WAVs. Outputs are separate from final experiment
results. This is a pipeline check, not hyperparameter selection or a final score.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import time
import urllib.request
from importlib.metadata import version

import numpy as np
import torch

from clap_spectral_robustness.audio.spectral_sub import SpectralSubtractor
from clap_spectral_robustness.data.dataset import ESC50Dataset
from clap_spectral_robustness.data.prompts import ESC50_CLASSES
from clap_spectral_robustness.experiment.runner import run_full_benchmark
from clap_spectral_robustness.model.clap_classifier import ClapZeroShotClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/ESC-50'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/pilot_dev'))
    parser.add_argument('--samples-per-class', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.samples_per_class <= 8:
        parser.error('samples-per-class must be between 1 and 8 for fold 1')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    started = time.perf_counter()
    base_url = 'https://raw.githubusercontent.com/karolpiczak/ESC-50/master/'
    metadata_path = args.data_dir / 'meta/esc50.csv'
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    if not metadata_path.exists():
        urllib.request.urlretrieve(base_url + 'meta/esc50.csv', metadata_path)
    metadata_bytes = metadata_path.read_bytes()
    rows = sorted(csv.DictReader(io.StringIO(metadata_bytes.decode('utf-8'))),
                  key=lambda row: row['filename'])
    rng = np.random.default_rng(args.seed)
    selected = []
    for target in range(50):
        candidates = [row for row in rows if int(row['fold']) == 1 and int(row['target']) == target]
        indices = rng.choice(len(candidates), args.samples_per_class, replace=False)
        selected.extend(candidates[index] for index in indices)
    audio_dir = args.data_dir / 'audio'
    audio_dir.mkdir(exist_ok=True)
    for index, row in enumerate(selected):
        path = audio_dir / row['filename']
        if not path.exists():
            urllib.request.urlretrieve(base_url + 'audio/' + row['filename'], path)
        print(f'Data ready: {index + 1}/{len(selected)}', flush=True)
    dataset = ESC50Dataset(args.data_dir, folds=[1],
                           samples_per_class=args.samples_per_class, seed=args.seed)
    assert {row['filename'] for row in selected} == {row['filename'] for row in dataset.metadata}
    classifier = ClapZeroShotClassifier(class_names=ESC50_CLASSES, batch_size=args.batch_size)
    print('Model ready; starting 13-condition pilot.', flush=True)
    inference_started = time.perf_counter()
    summary, detailed = run_full_benchmark(classifier, dataset, SpectralSubtractor(), seed=args.seed)
    assert len(summary) == 13 and len(detailed) == 13 * len(dataset)
    assert np.allclose(summary.loc[summary.condition == 'noisy', 'mean_snr'],
                       summary.loc[summary.condition == 'noisy', 'snr_db'], atol=.01)
    paired = detailed[detailed.condition == 'noisy'].merge(
        detailed[detailed.condition == 'denoised'],
        on=['filename', 'noise_type', 'target_snr_db'], suffixes=('_noisy', '_denoised'),
        validate='one_to_one')
    paired['helped'] = ~paired.correct_noisy & paired.correct_denoised
    paired['hurt'] = paired.correct_noisy & ~paired.correct_denoised
    counts = paired.groupby(['noise_type', 'target_snr_db'])[['helped', 'hurt']].sum().reset_index()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / 'summary_metrics.csv', index=False)
    detailed.to_csv(args.output_dir / 'detailed_predictions.csv', index=False)
    counts.to_csv(args.output_dir / 'paired_changes.csv', index=False)
    from huggingface_hub import try_to_load_from_cache
    cached_config = try_to_load_from_cache(classifier.model_name, 'config.json')
    revision = (Path(cached_config).parent.name if isinstance(cached_config, str)
                else getattr(classifier.model.config, '_commit_hash', None))
    config = dict(
        purpose='development pilot only; not final evaluation or dev tuning',
        folds=[1], samples_per_class=args.samples_per_class, num_clips=len(dataset), seed=args.seed,
        model_name=classifier.model_name, device=classifier.device,
        model_revision=revision,
        prompt_template=classifier.prompt_template, class_names=classifier.class_names,
        alpha=1.5, beta=.02, domain='power', n_fft=1024, hop_length=256,
        noise_protocol='independent_seedsequence_streams_v1',
        metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest(),
        audio_sha256={row['filename']: hashlib.sha256((audio_dir / row['filename']).read_bytes()).hexdigest()
                      for row in dataset.metadata},
        packages={name: version(name) for name in ['torch', 'transformers', 'numpy', 'scipy', 'soundfile']},
        python=platform.python_version(), inference_seconds=time.perf_counter()-inference_started,
        total_seconds=time.perf_counter()-started,
    )
    (args.output_dir / 'experiment_config.json').write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    print(summary.to_string(index=False), flush=True)
    print(counts.to_string(index=False), flush=True)
    print(f'PILOT COMPLETE: {args.output_dir}; {config["inference_seconds"]:.1f}s inference', flush=True)


if __name__ == '__main__':
    main()
