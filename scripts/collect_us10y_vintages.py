"""Collect development-only DGS10 release and revision events from ALFRED."""
from __future__ import annotations

import argparse
import io
import re
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

FORM = 'https://alfred.stlouisfed.org/series/downloaddata?seid=DGS10'
FIRST_OBSERVATION = '2019-01-01'
LAST_DEVELOPMENT_DATE = '2025-12-31'
BATCH_SIZE = 200


def fetch_development_vintages() -> pd.DataFrame:
    with urlopen(FORM, timeout=45) as response:
        page = response.read().decode('utf-8')
    vintages = sorted(set(re.findall(r'<option value="(\d{4}-\d{2}-\d{2})">', page)))
    vintages = [v for v in vintages if FIRST_OBSERVATION <= v <= LAST_DEVELOPMENT_DATE]
    if not vintages:
        raise RuntimeError('ALFRED returned no pre-cutoff vintage dates')
    batches = []
    for i in range(0, len(vintages), BATCH_SIZE):
        selected = vintages[i:i + BATCH_SIZE]
        fields = {
            'form[units]': 'lin', 'form[obs_start_date]': FIRST_OBSERVATION,
            'form[obs_end_date]': min(LAST_DEVELOPMENT_DATE, selected[-1]),
            'form[selected_vintage_dates][]': selected, 'form[file_type]': '1',
            'form[file_format]': 'csv', 'form[download_data]': '',
        }
        with urlopen(FORM, urlencode(fields, doseq=True).encode(), timeout=60) as response:
            archive = io.BytesIO(response.read())
        with ZipFile(archive) as downloaded:
            name, = (p for p in downloaded.namelist() if p.endswith('.csv'))
            with downloaded.open(name) as stream:
                batches.append(pd.read_csv(stream, usecols=['period_start_date', 'DGS10', 'realtime_start_date']))
        print(f'ALFRED vintage batch {selected[0]} through {selected[-1]}', flush=True)
    data = pd.concat(batches, ignore_index=True).rename(columns={
        'period_start_date': 'obs_date', 'DGS10': 'value', 'realtime_start_date': 'realtime_start',
    })
    data['value'] = pd.to_numeric(data.value, errors='coerce')
    data = data.dropna().drop_duplicates().sort_values(['obs_date', 'realtime_start'])
    if (data.obs_date.gt(LAST_DEVELOPMENT_DATE) | data.realtime_start.gt(LAST_DEVELOPMENT_DATE)).any():
        raise ValueError('ALFRED export includes an observation or vintage beyond the development boundary')
    if data.duplicated(['obs_date', 'realtime_start']).any() or data.empty:
        raise ValueError('ALFRED export is empty or contains conflicting same-vintage values')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'{args.out} already exists. Use a new path to preserve the archived snapshot.')
    data = fetch_development_vintages()
    with args.out.open('x', encoding='utf-8', newline='') as stream:
        data.to_csv(stream, index=False, lineterminator='\n')
    print(f'Wrote {len(data)} releases for {data.obs_date.nunique()} observations to {args.out}')


if __name__ == '__main__':
    main()
