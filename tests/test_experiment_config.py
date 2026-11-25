import json
import pytest
from clap_spectral_robustness.config import load_frozen_config


@pytest.fixture
def frozen_file(tmp_path):
    path = tmp_path / 'best.json'
    path.write_text(json.dumps(dict(alpha=2., beta=.05, domain='power',
                                   dev_folds=[1], model_name='clap-test')))
    return path


def test_load_selected_parameters(frozen_file):
    config = load_frozen_config(frozen_file, [2, 3, 4, 5], 'clap-test')
    assert config['alpha'] == 2. and config['beta'] == .05


def test_reject_development_leakage(frozen_file):
    with pytest.raises(ValueError, match='overlap'):
        load_frozen_config(frozen_file, [1, 2], 'clap-test')


def test_reject_different_model(frozen_file):
    with pytest.raises(ValueError, match='same CLAP'):
        load_frozen_config(frozen_file, [2], 'other-model')


@pytest.mark.parametrize('field,value', [('alpha', float('nan')), ('beta', -1), ('domain', 'unknown')])
def test_reject_invalid_parameters(frozen_file, field, value):
    config = json.loads(frozen_file.read_text())
    config[field] = value
    frozen_file.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='Invalid'):
        load_frozen_config(frozen_file, [2], 'clap-test')
