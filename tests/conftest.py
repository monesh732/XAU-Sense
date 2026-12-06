from pathlib import Path

import pytest

from preprocess.point_in_time import DEVELOPMENT_CUTOFF, csv_prefix

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='session')
def development_fixture_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp('development_inputs')
    (root / 'data').mkdir()
    (root / 'out').mkdir()
    (root / 'data/XAUUSD_H1.csv').write_bytes(csv_prefix(ROOT / 'data/XAUUSD_H1.csv', DEVELOPMENT_CUTOFF).getvalue())
    for filename, stop in [
        ('xauusd_d1_clean.csv', DEVELOPMENT_CUTOFF),
        ('features_experiment_A.csv', '2025-12-27'),
        ('features_experiment_B.csv', '2025-12-27'),
    ]:
        path = Path('out') / filename
        (root / path).write_bytes(csv_prefix(ROOT / path, stop).getvalue())
    return root


@pytest.fixture
def development_api(monkeypatch, development_fixture_dir):
    from api import main

    monkeypatch.setattr(main, 'ROOT', development_fixture_dir)
