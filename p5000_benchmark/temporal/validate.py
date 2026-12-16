"""Check a downloaded temporal pilot before transferring or training it."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .collect import AREAS, BANDS
from .train import TemporalDataset


def check_area(folder, split):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest['area'], manifest['split'], manifest['bands']) != (folder.name, split, list(BANDS)):
        raise ValueError('Unexpected area, geographic split, or band order')
    rows = manifest['dates']
    size = manifest['settings'][1]
    dates = {datetime.fromisoformat(row['date']).date() for row in rows}
    files = {row['file'] for row in rows}
    if len(rows) < 4 or len(rows) != len(dates) or len(rows) != len(files):
        raise ValueError('Expected at least four distinct dates and files')
    for name in sorted(files):
        path = folder / name
        with np.load(path, allow_pickle=False) as frame:
            for key, channels in [('optical', len(BANDS)), ('sar', 2)]:
                values = frame[key]
                if values.shape != (channels, size, size) or not np.isfinite(values).all():
                    raise ValueError(f'{name}: unexpected {key} shape or nonfinite values')
            for key in ('clear', 'cloud', 'sar_valid'):
                mask = frame[key]
                if mask.shape != (size, size) or mask.dtype != np.bool_:
                    raise ValueError(f'{name}: invalid {key} mask')
            if np.any(frame['clear'] & frame['cloud']):
                raise ValueError(f'{name}: clear and cloud masks overlap')
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/temporal_pilot'))
    args = parser.parse_args()
    expected_areas = {area for area, _, _, _ in AREAS}
    extra_areas = {path.parent.name for path in args.data.glob('*/manifest.json')} - expected_areas
    if extra_areas:
        raise SystemExit('Unexpected area manifests in the pilot: ' + ', '.join(sorted(extra_areas)))
    valid = {}
    for area, _, _, split in AREAS:
        folder = args.data / area
        try:
            valid[area] = check_area(folder, split)
        except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, BadZipFile) as exc:
            print(f'{area} [{split}]: {exc}')

    print(f'Complete areas: {len(valid)}/{len(AREAS)}. Paired observations: {sum(valid.values())}.')
    if len(valid) != len(AREAS):
        raise SystemExit('Pilot incomplete or invalid. See the area errors above.')

    failed_splits = []
    for split in ('train', 'val', 'test'):
        try:
            dataset = TemporalDataset(args.data, split, patch=256)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            print(f'{split}: {exc}')
            failed_splits.append(split)
            continue
        samples = Counter(row[0] for row in dataset.samples)
        coverage = ', '.join(f'{area}={samples[area]}' for area, _, _, group in AREAS if group == split)
        print(f'{split}: {len(dataset)} usable samples ({coverage})')

    if failed_splits:
        raise SystemExit('No usable training or evaluation split: ' + ', '.join(failed_splits))
    print('PASS: pilot files are readable and all three splits have usable samples.')


if __name__ == '__main__':
    main()
