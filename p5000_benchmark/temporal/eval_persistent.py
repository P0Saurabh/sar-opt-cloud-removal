"""Evaluate temporal checkpoints on real persistent-cloud monsoon sequences.

Unlike TemporalDataset (which greedily picks the 2 clearest context dates),
PersistentCloudDataset selects neighboring dates that also carry real clouds
so we can measure reconstruction directly on pixels hidden on EVERY date.

Run from repository root:
  python -m p5000_benchmark.temporal.eval_persistent \
    --data data/persistent_cloud_eval \
    --checkpoints v4_w48=p5000_benchmark/outputs/20261216_170405/v4_w48/best.pt \
                  v4_no_temporal=p5000_benchmark/outputs/20261216_170405/v4_w48_no_temporal/best.pt \
    --out p5000_benchmark/outputs/persistent_eval_baseline
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from p5000_benchmark.temporal.train import (
    BANDS,
    TemporalCloudNetV4,
    cloud_metrics,
    day,
    load_frame,
    nearest_clear_baseline,
)


def select_cloudy_contexts(rows, t, exclude, max_gap, k, patch_clear, min_clear=0.05, max_clear=0.80):
    """Pick k distinct neighbor dates that still have substantial cloud cover."""
    candidates = []
    for i, r in enumerate(rows):
        if i in exclude:
            continue
        gap = abs(day(r) - day(rows[t]))
        if not 0 < gap <= max_gap:
            continue
        c = patch_clear[i]
        # Prefer partial-to-heavy cloudy context (not 100% clear, not 100% blank)
        if min_clear <= c <= max_clear:
            score = (1.0 - abs(c - 0.35)) / (1.0 + gap / max_gap)
            candidates.append((score, i))
    if len(candidates) < k:
        # Fallback to cloudiest available neighbors within max_gap
        used = {i for _, i in candidates} | set(exclude)
        extra = [
            ((1.0 - patch_clear[i]) / (1.0 + abs(day(r) - day(rows[t])) / max_gap), i)
            for i, r in enumerate(rows)
            if i not in used and 0 < abs(day(r) - day(rows[t])) <= max_gap
        ]
        candidates.extend(extra)
    candidates.sort(reverse=True)
    return [i for _, i in candidates[:k]]


class PersistentCloudDataset(Dataset):
    """Real cloudy target + real cloudy context sequences with overlapping hidden ground."""

    def __init__(self, root, split='test', patch=256, max_gap=45, contexts=2, min_target_valid=0.90, min_overlap=0.10):
        self.samples = []
        self.patch = patch
        for manifest in sorted(Path(root).glob('*/manifest.json')):
            m = json.loads(manifest.read_text())
            if m['split'] != split:
                continue
            if m['bands'] != list(BANDS):
                raise ValueError(f'Unexpected bands in {manifest}')
            rows = m['dates']
            paths = [str(manifest.parent / r['file']) for r in rows]
            masks = []
            for path in paths:
                with np.load(path) as z:
                    masks.append((z['clear'], z['cloud'], z['sar_valid']))
            h, w = masks[0][0].shape
            for t, target in enumerate(rows):
                if target['clear'] < 0.05:
                    continue
                donors = [d for d, r in enumerate(rows) if d != t and 0 < abs(day(r) - day(target)) <= max_gap and r['cloud'] > 0.15]
                if not donors:
                    continue
                for y in range(0, h - patch + 1, patch):
                    for x in range(0, w - patch + 1, patch):
                        sl = np.s_[y:y + patch, x:x + patch]
                        t_valid = masks[t][0][sl] & masks[t][2][sl]
                        if t_valid.mean() < min_target_valid:
                            continue
                        patch_clear = [float(masks[i][0][sl].mean()) for i in range(len(rows))]
                        for d in donors:
                            cloud = masks[d][1][sl]
                            if not 0.15 <= cloud.mean() <= 0.95:
                                continue
                            if (t_valid & cloud).mean() < 0.10:
                                continue
                            other = select_cloudy_contexts(rows, t, {t, d}, max_gap, contexts, patch_clear)
                            if len(other) < contexts:
                                continue
                            ctx_clear = np.logical_or.reduce([masks[i][0][sl] for i in other])
                            both_hidden = t_valid & cloud & (~ctx_clear)
                            if float(both_hidden.mean()) < min_overlap:
                                continue
                            deltas = [(day(rows[i]) - day(target)) / max_gap for i in other]
                            self.samples.append((m['area'], paths[t], paths[d], [paths[i] for i in other], deltas, y, x))
        if not self.samples:
            raise RuntimeError(f'No persistent-cloud {split} samples in {root} (min_overlap={min_overlap})')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        area, tp, dp, cp, deltas, y, x = self.samples[i]
        p = self.patch
        sl = np.s_[..., y:y + p, x:x + p]
        target, donor = load_frame(tp), load_frame(dp)
        truth = target['optical'][sl].astype(np.float32)
        target_valid = (target['clear'][sl] & target['sar_valid'][sl])[None].astype(np.float32)
        cloud = donor['cloud'][sl][None]
        observed = np.where(cloud, donor['optical'][sl], truth).astype(np.float32)
        frames = [load_frame(path) for path in cp]
        valid = np.stack([f['clear'][sl] for f in frames])[:, None]
        context = np.stack([f['optical'][sl] for f in frames]).astype(np.float32) * valid
        return dict(
            observed=observed,
            cloud=cloud.astype(np.float32),
            target_valid=target_valid,
            truth=truth,
            sar=target['sar'][sl].astype(np.float32),
            context=context,
            valid=valid.astype(np.float32),
            delta=np.array(deltas, np.float32),
            area=area,
        )


def eval_checkpoint(name, ckpt_path, loader, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck.get('config', {})
    width = int(cfg.get('width', 48))
    dropout = float(cfg.get('dropout', 0.05))
    single_date = bool(cfg.get('single_date', False))
    without_sar = bool(cfg.get('without_sar', False))

    model = TemporalCloudNetV4(width=width, dropout=dropout).to(device)
    model.load_state_dict(ck.get('state', ck))
    model.eval()

    buckets = {
        'all_cloudy': defaultdict(float),
        'both_hidden': defaultdict(float),
        'ctx_visible': defaultdict(float),
    }
    n_samples = 0
    hidden_fracs = []

    with torch.no_grad():
        for batch in loader:
            b = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
            eval_mask = b['cloud'] * b['target_valid']
            ctx_any = b['valid'].amax(dim=1)
            both_hidden = eval_mask * (1.0 - ctx_any)
            ctx_visible = eval_mask * ctx_any
            hidden_fracs.extend((both_hidden.sum((1, 2, 3)) / eval_mask.sum((1, 2, 3)).clamp_min(1)).cpu().tolist())

            if single_date:
                b['valid'].zero_()
                b['context'].zero_()
            if without_sar:
                b['sar'].zero_()

            pred = model(b['observed'], b['cloud'], b['sar'], b['context'], b['valid'], b['delta'])
            n_samples += len(pred)
            for key, mask in [('all_cloudy', eval_mask), ('both_hidden', both_hidden), ('ctx_visible', ctx_visible)]:
                m = cloud_metrics(pred, b['truth'], mask)
                vn = m.pop('valid_n')
                buckets[key]['valid_n'] += vn
                for mk, mv in m.items():
                    buckets[key][mk] += mv

    summary = {'name': name, 'samples': n_samples, 'mean_hidden_share_of_cloud': round(float(np.mean(hidden_fracs)), 4)}
    for key, agg in buckets.items():
        vn = max(agg['valid_n'], 1)
        summary[key] = {
            'n': int(agg['valid_n']),
            'cloud_PSNR': round(agg['cloud_PSNR'] / vn, 4),
            'cloud_MAE': round(agg['cloud_MAE'] / vn, 5),
            'cloud_SAM': round(agg['cloud_SAM'] / vn, 4),
            'cloud_NDVI_Err': round(agg['cloud_NDVI_Err'] / vn, 5),
        }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/persistent_cloud_eval')
    p.add_argument('--split', default='test', choices=('val', 'test'))
    p.add_argument('--min-overlap', type=float, default=0.10)
    p.add_argument('--max-vram-gb', type=float, default=8.0, help='Hard CUDA VRAM cap in GB (<=0 disables)')
    p.add_argument('--checkpoints', nargs='+', required=True, help='name=path pairs')
    p.add_argument('--out', default='p5000_benchmark/outputs/persistent_eval_report')
    args = p.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda' and args.max_vram_gb > 0:
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        frac = min(0.95, max(0.05, args.max_vram_gb / total_gb))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        torch.cuda.reset_peak_memory_stats(0)
        print(f'CUDA VRAM cap: {args.max_vram_gb:.2f} GB / {total_gb:.2f} GB', flush=True)
    ds = PersistentCloudDataset(args.data, split=args.split, min_overlap=args.min_overlap)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    print(f'PersistentCloudDataset({args.split}): {len(ds)} samples (min_overlap={args.min_overlap:.0%}) on {device}', flush=True)

    results = []
    for item in args.checkpoints:
        name, path = item.split('=', 1)
        res = eval_checkpoint(name, path, loader, device)
        results.append(res)
        bh = res['both_hidden']
        cv = res['ctx_visible']
        ac = res['all_cloudy']
        print(
            f"[{name}] all={ac['cloud_PSNR']:.2f} dB | "
            f"both_hidden(n={bh['n']})={bh['cloud_PSNR']:.2f} dB, SAM={bh['cloud_SAM']:.2f}, NDVI={bh['cloud_NDVI_Err']:.4f} | "
            f"ctx_visible(n={cv['n']})={cv['cloud_PSNR']:.2f} dB",
            flush=True,
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'persistent_{args.split}_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    with (out_dir / f'persistent_{args.split}_results.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['name', 'samples', 'both_hidden_PSNR', 'both_hidden_SAM', 'both_hidden_NDVI_Err', 'ctx_visible_PSNR', 'all_cloudy_PSNR'])
        for r in results:
            w.writerow([
                r['name'], r['samples'],
                r['both_hidden']['cloud_PSNR'], r['both_hidden']['cloud_SAM'], r['both_hidden']['cloud_NDVI_Err'],
                r['ctx_visible']['cloud_PSNR'], r['all_cloudy']['cloud_PSNR'],
            ])
    print(f'Saved {out_dir}', flush=True)


if __name__ == '__main__':
    main()
