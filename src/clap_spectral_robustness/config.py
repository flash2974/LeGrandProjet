"""Validate development-selected parameters without loading the inference stack."""

import json
import math
from pathlib import Path


def load_frozen_config(path, evaluation_folds, model_name):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    if set(evaluation_folds) & set(config['dev_folds']):
        raise ValueError('Evaluation folds overlap the development folds.')
    if config['model_name'] != model_name:
        raise ValueError('Use the same CLAP model for development and evaluation.')
    alpha, beta = float(config['alpha']), float(config['beta'])
    if (not math.isfinite(alpha) or alpha < 0 or not 0 <= beta <= 1
            or config['domain'] not in ('power', 'magnitude')):
        raise ValueError('Invalid denoising parameters in frozen configuration.')
    return config
