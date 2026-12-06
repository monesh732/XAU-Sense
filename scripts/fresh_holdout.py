#!/usr/bin/env python
"""Score preselected development artifacts on a separately supplied evaluation snapshot."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.train_experiments import _binary_clf_metrics, prepare_features, require_matched_dates
from preprocess.point_in_time import csv_prefix


def evaluation_dates(artifact, experiment, start, end):
    start, end = pd.to_datetime(start, utc=True), pd.to_datetime(end, utc=True)
    if start >= end:
        raise ValueError('Evaluation start must precede the outcome cutoff')
    if artifact.get('experiment') != experiment or not {'cutoff', 'last_label_end_utc'} <= artifact.keys():
        raise ValueError('Evaluation requires a development artifact with recorded label maturity')
    fitted_as_of = pd.to_datetime(artifact['cutoff'], utc=True)
    last_outcome = pd.to_datetime(artifact['last_label_end_utc'], utc=True)
    if pd.isna(fitted_as_of) or pd.isna(last_outcome) or not last_outcome < fitted_as_of <= start:
        raise ValueError('The development artifact must have been fit before evaluation starts')
    return start, end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features-a', type=Path, required=True)
    parser.add_argument('--features-b', type=Path, required=True)
    parser.add_argument('--model-a', type=Path, required=True)
    parser.add_argument('--model-b', type=Path, required=True)
    parser.add_argument('--start', required=True, help='First eligible evaluation prediction date, UTC')
    parser.add_argument('--outcome-cutoff', required=True, help='Exclusive UTC date for realized evaluation outcomes')
    parser.add_argument('--out', type=Path, required=True, help='New metrics CSV')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output path to preserve prior evaluations')

    runs = []
    for exp, features, model in (('A', args.features_a, args.model_a), ('B', args.features_b, args.model_b)):
        artifact = joblib.load(model)
        start, end = evaluation_dates(artifact, exp, args.start, args.outcome_cutoff)
        data = pd.read_csv(csv_prefix(features, end), parse_dates=['date'], index_col='date')
        if data.empty or data.index.min().date() < start.date():
            raise ValueError('Supply a separate evaluation feature snapshot beginning on or after --start')
        X, y, timing = prepare_features(data, exp, cutoff=end, lower_bound=start)
        if X.empty or list(X.columns) != artifact['features']:
            raise ValueError('No mature evaluation rows or feature schema differs from the development artifact')
        runs.append((artifact, (X, y, timing)))

    require_matched_dates(runs[0][1], runs[1][1])
    rows = []
    for artifact, (X, y, timing) in runs:
        prob = artifact['model'].predict_proba(X)[:, 1]
        rows.append(dict(experiment=artifact['experiment'], model=artifact['best_model'], n_test=len(y),
                         last_label_end_utc=timing.label_end_utc.iloc[-1].isoformat(),
                         **_binary_clf_metrics(y, prob > 0.5, prob)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8', newline='') as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)


if __name__ == '__main__':
    main()
