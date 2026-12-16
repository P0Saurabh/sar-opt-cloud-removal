"""Create or verify an independent, content-hashed temporal benchmark snapshot."""
import argparse
import json
import shutil
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .collect import AREAS
from .train import TemporalDataset, atomic_json, sample_digest
from .upload_hf import sha256_file
from .validate import check_area


def describe(root, protocol, allowed_areas=None):
    counts, hashes, areas, coverage = {}, {}, {}, {}
    @lru_cache(maxsize=64)
    def masks(path):
        with np.load(path,allow_pickle=False) as z:
            return z['clear']&z['sar_valid'],z['cloud']
    for split in ('train', 'val', 'test'):
        ds = TemporalDataset(root, split, protocol['patch'], protocol['max_gap'],
                             protocol['contexts'], protocol['min_target_valid'],
                             stride=protocol['train_stride'] if split=='train' else protocol['patch'],
                             allowed_areas=allowed_areas)
        counts[split] = len(ds)
        areas[split] = dict(sorted(Counter(row[0] for row in ds.samples).items()))
        hashes[split] = sample_digest(ds.samples, root)
        bins={f'{lo}-{lo+20}%':0 for lo in range(0,100,20)}
        for _,t,d,_,_,y,x in ds.samples:
            sl=np.s_[y:y+protocol['patch'],x:x+protocol['patch']]
            valid=masks(t)[0][sl]
            cloud=masks(d)[1][sl]&valid
            fraction=float(cloud.sum())/max(1,int(valid.sum()))
            lo=min(80,int(fraction*5)*20)
            bins[f'{lo}-{lo+20}%']+=1
        coverage[split]=bins
    if any(set(areas[s]) & set(areas[t]) for s,t in [('train','val'),('train','test'),('val','test')]):
        raise ValueError('AOI leakage across splits')
    return counts, areas, hashes, coverage


def verify(root):
    root=Path(root)
    lock_path=root/'dataset_lock.json'
    lock=json.loads(lock_path.read_text(encoding='utf-8'))
    actual={p.relative_to(root).as_posix() for p in root.glob('*/manifest.json')}
    expected={name for name in lock['files'] if name.endswith('/manifest.json')}
    if actual!=expected: raise ValueError('Unexpected or missing AOI manifest in snapshot')
    for filename, digest in lock['files'].items():
        path=root/filename
        if not path.is_file() or sha256_file(path)!=digest:
            raise ValueError(f'Snapshot file changed or missing: {filename}')
    print(f"Verified {len(lock['files'])} snapshot files; lock SHA256={sha256_file(lock_path)}",flush=True)
    return lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('data/temporal_pilot_v2'))
    parser.add_argument('--out',type=Path,help='New independent snapshot folder')
    parser.add_argument('--verify',type=Path,help='Verify an existing snapshot and exit')
    parser.add_argument('--patch',type=int,default=256)
    parser.add_argument('--train-stride',type=int,default=256)
    parser.add_argument('--max-gap',type=float,default=45)
    parser.add_argument('--contexts',type=int,default=2)
    parser.add_argument('--min-target-valid',type=float,default=.9)
    parser.add_argument('--allow-one-test-aoi',action='store_true',help='Explicitly allow a weak one-test-AOI pilot')
    args=parser.parse_args()
    if args.verify:
        verify(args.verify)
        return
    if args.patch<16 or args.patch%4 or not 0<args.train_stride<=args.patch:
        parser.error('Invalid patch or stride')
    known={name:split for name,_,_,split in AREAS}
    completed=sorted(args.source.glob('*/manifest.json'))
    if not completed: raise RuntimeError('No completed AOIs (manifest.json required)')
    settings=None; files=[]; completed_names=[]
    for path in completed:
        name=path.parent.name
        if name not in known: raise ValueError(f'Unknown AOI {name}')
        check_area(path.parent,known[name])
        m=json.loads(path.read_text(encoding='utf-8'))
        if settings is None: settings=m['settings']
        elif settings!=m['settings']: raise ValueError(f'Collection protocol differs at {name}')
        completed_names.append(name)
        files.append(path)
        for row in m['dates']:
            if Path(row['file']).name!=row['file']: raise ValueError('Unsafe frame filename')
            files.append(path.parent/row['file'])
    protocol=dict(patch=args.patch,train_stride=args.train_stride,max_gap=args.max_gap,
                  contexts=args.contexts,min_target_valid=args.min_target_valid)
    counts,areas,hashes,coverage=describe(args.source,protocol,set(completed_names))
    weak_test=len(areas['test'])<2
    report=dict(protocol=protocol,collection_settings=settings,completed_aois=completed_names,
                missing_aois=sorted(set(known)-set(completed_names)),counts=counts,areas=areas,
                sample_sha256=hashes,cloud_coverage_counts=coverage,one_test_aoi_pilot=weak_test)
    print(json.dumps(report,indent=2),flush=True)
    if weak_test and not args.allow_one_test_aoi:
        raise RuntimeError('Only one usable test AOI. Collect another or explicitly allow a limited pilot.')
    if args.out is None: return
    dest=args.out.resolve()
    if dest.exists(): raise FileExistsError(f'Use a new snapshot folder: {dest}')
    stage=dest.with_name('.'+dest.name+'.building')
    if stage.exists(): raise FileExistsError(f'Previous incomplete snapshot exists: {stage}')
    stage.mkdir(parents=True)
    required=sum(p.stat().st_size for p in files)
    if shutil.disk_usage(stage).free<required+1024**3:
        raise RuntimeError('Not enough free disk space for an independent snapshot')
    file_hashes={}
    for src in files:
        rel=src.relative_to(args.source)
        dst=stage/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst)
        file_hashes[rel.as_posix()]=sha256_file(dst)
    # Count and hash again on the copy (not the mutable collection directory).
    copied=describe(stage,protocol)
    if copied!=(counts,areas,hashes,coverage):
        raise RuntimeError('Collection changed while copying; do not use incomplete snapshot')
    report['files']=file_hashes
    atomic_json(stage/'dataset_lock.json',report)
    stage.rename(dest)
    verify(dest)
    print(f'READY: {dest}',flush=True)


if __name__=='__main__':
    main()
