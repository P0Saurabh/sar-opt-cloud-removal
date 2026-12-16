"""Collect held-out monsoon AOIs and audit overlapping persistent-cloud patches.

Run from the repository root:
  python -m p5000_benchmark.temporal.collect_persistent_eval --out data/persistent_cloud_eval
  python -m p5000_benchmark.temporal.collect_persistent_eval --out data/persistent_cloud_eval --audit-only
"""
import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

from p5000_benchmark.temporal.collect import STAC, collect_area
from p5000_benchmark.temporal.train import TemporalDataset

# Geographically disjoint monsoon validation and test AOIs (lon, lat).
MONSOON_EVAL_AREAS = [
    ('konkan_monsoon_val', 73.32, 16.99, 'val'),
    ('meghalaya_monsoon_val', 91.73, 25.27, 'val'),
    ('malabar_monsoon_test', 75.78, 11.25, 'test'),
    ('sundarbans_monsoon_test', 88.85, 22.15, 'test'),
    ('brahmaputra_monsoon_test', 94.22, 26.75, 'test'),
]


def audit_persistent_samples(data_root, min_overlap=0.15, patch=256, max_gap=45, contexts=2):
    """Find val/test patches where the same pixels are hidden in target and all contexts."""
    summary = {}
    for split in ('val', 'test'):
        try:
            ds = TemporalDataset(data_root, split, patch=patch, max_gap=max_gap, contexts=contexts)
        except RuntimeError as exc:
            summary[split] = {'total': 0, 'persistent': 0, 'error': str(exc), 'indices': []}
            continue
        persistent = []
        for idx in range(len(ds)):
            sample = ds[idx]
            target_cloud = sample['cloud'][0] > 0.5
            ctx_clear = sample['valid'][:, 0].max(axis=0) > 0.5
            both_hidden = target_cloud & (~ctx_clear) & (sample['target_valid'][0] > 0.5)
            overlap_frac = float(both_hidden.mean())
            cloud_frac = float(target_cloud.mean())
            ctx_cov = float((ctx_clear & target_cloud).sum() / max(int(target_cloud.sum()), 1))
            if overlap_frac >= min_overlap:
                persistent.append({
                    'index': idx,
                    'area': sample['area'],
                    'target_cloud_frac': round(cloud_frac, 4),
                    'overlap_hidden_frac': round(overlap_frac, 4),
                    'ctx_coverage_on_cloud': round(ctx_cov, 4),
                })
        summary[split] = {
            'total': len(ds),
            'persistent': len(persistent),
            'min_overlap': min_overlap,
            'samples': persistent,
        }
        print(f'[{split}] total={len(ds)}, persistent(overlap>={min_overlap:.0%})={len(persistent)}', flush=True)
    out_path = Path(data_root) / 'persistent_eval_manifest.json'
    out_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Wrote {out_path}', flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='data/persistent_cloud_eval')
    p.add_argument('--dates', default='2025-05-01/2025-10-15')
    p.add_argument('--size', type=int, default=768)
    p.add_argument('--max-dates', type=int, default=20)
    p.add_argument('--max-sar-gap', type=float, default=12)
    p.add_argument('--balanced-clouds', action='store_true', default=True)
    p.add_argument('--dn-offset', type=int, choices=[-1000, 0], default=None)
    p.add_argument('--min-overlap', type=float, default=0.15)
    p.add_argument('--audit-only', action='store_true')
    args = p.parse_args()

    if not args.audit_only:
        from pystac_client import Client
        from pystac_client.stac_api_io import StacApiIO

        catalog = Client.open(STAC, stac_io=StacApiIO(timeout=30, max_retries=2))
        with rasterio.Env(GDAL_HTTP_TIMEOUT='45', GDAL_HTTP_MAX_RETRY='2', GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'):
            for area in MONSOON_EVAL_AREAS:
                try:
                    collect_area(catalog, area, args)
                except Exception as exc:
                    print(f'FAILED {area[0]}: {exc}', flush=True)

    audit_persistent_samples(args.out, min_overlap=args.min_overlap)


if __name__ == '__main__':
    main()
