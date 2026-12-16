"""Reconstruct a genuinely cloudy stored satellite observation (no clear target input)."""
import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
import torch

from .collect import BANDS
from .baselines import DSen2CRLite, GLFCRLite, UnCRtainTSLite
from .train import TemporalCloudNet,TemporalCloudNetV2,TemporalCloudNetV3,TemporalCloudNetV4,TemporalCloudNetV5,day,load_frame,select_contexts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--area-dir',required=True); p.add_argument('--checkpoint',required=True)
    p.add_argument('--target-index',type=int,required=True); p.add_argument('--out',required=True)
    args=p.parse_args(); folder=Path(args.area_dir)
    m=json.loads((folder/'manifest.json').read_text()); rows=m['dates']; t=args.target_index
    if m['bands']!=list(BANDS) or not 0<=t<len(rows): p.error('Invalid band list or target index')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=torch.load(args.checkpoint,map_location=device,weights_only=False)
    cfg=ck['config']
    if cfg['bands']!=list(BANDS): raise ValueError('Incompatible checkpoint bands')
    single_date=bool(cfg.get('single_date',False))
    max_gap=float(cfg.get('max_gap',45))
    contexts=int(cfg.get('contexts',2))

    target=load_frame(str(folder/rows[t]['file']))
    observed=target['optical'].astype(np.float32); sar=target['sar'].astype(np.float32)
    if cfg.get('without_sar',False): sar.fill(0)
    h,w=observed.shape[-2:]
    clear_mask=target['clear'].astype(bool)
    sar_ok=target['sar_valid'].astype(bool)
    # Reconstruct all non-clear pixels (clouds and SCL outside [4,5,6]) wherever SAR is valid.
    reconstruct=(~clear_mask)&sar_ok
    cloud=reconstruct[None].astype(np.float32)

    if single_date:
        others=[]
        valid=np.zeros((contexts,1,h,w),np.float32)
        context=np.zeros((contexts,12,h,w),np.float32)
        delta=np.zeros((contexts,),np.float32)
    else:
        others=select_contexts(rows,t,{t},max_gap,contexts)
        if len(others)<contexts: p.error(f'{contexts} distinct neighboring dates within {max_gap:g} days are required')
        ctx=[load_frame(str(folder/rows[i]['file'])) for i in others]
        valid=np.stack([f['clear'] for f in ctx])[:,None].astype(np.float32)
        erode=int(cfg.get('context_erode',0))
        if erode:
            valid=(1-torch.nn.functional.max_pool2d(1-torch.from_numpy(valid),2*erode+1,stride=1,padding=erode)).numpy()
        context=np.stack([f['optical'] for f in ctx]).astype(np.float32)*valid
        delta=np.array([(day(rows[i])-day(rows[t]))/max_gap for i in others],np.float32)

    m_name=cfg.get('model','temporal_v1')
    mw=cfg['width']
    if m_name=='dsen2_cr_lite': model=DSen2CRLite(width=max(32,mw*2)).to(device)
    elif m_name=='glf_cr_lite': model=GLFCRLite(width=max(32,mw)).to(device)
    elif m_name=='uncrtaints_lite': model=UnCRtainTSLite(width=max(32,mw)).to(device)
    elif m_name=='temporal_v2': model=TemporalCloudNetV2(mw).to(device)
    elif m_name=='temporal_v3': model=TemporalCloudNetV3(mw).to(device)
    elif m_name=='temporal_v4': model=TemporalCloudNetV4(mw,dropout=cfg.get('dropout',.05)).to(device)
    elif m_name=='temporal_v5': model=TemporalCloudNetV5(mw).to(device)
    else: model=TemporalCloudNet(mw).to(device)
    model.load_state_dict(ck['state']); model.eval()
    size=cfg['patch']; stride=max(1,size*3//4)
    if min(h,w)<size: p.error('Stored grid smaller than checkpoint tile')
    out=np.zeros_like(observed); denominator=np.zeros((h,w),np.float32)
    win=np.outer(np.hanning(size+2)[1:-1],np.hanning(size+2)[1:-1]).astype(np.float32)
    ys=sorted(set(list(range(0,h-size+1,stride))+[h-size])); xs=sorted(set(list(range(0,w-size+1,stride))+[w-size]))
    with torch.no_grad():
        for y in ys:
            for x in xs:
                sl=np.s_[...,y:y+size,x:x+size]
                tensors=[torch.from_numpy(a[sl]).unsqueeze(0).to(device) for a in (observed,cloud,sar,context,valid)]
                pred=model(*tensors,torch.from_numpy(delta).unsqueeze(0).to(device))[0].cpu().numpy()
                out[sl]+=pred*win; denominator[y:y+size,x:x+size]+=win
    out/=denominator
    # Preserve valid clear optical pixels even where SAR is invalid; nodata only if neither clear nor SAR-reconstructed.
    out[:,clear_mask]=observed[:,clear_mask]
    out[:,~(clear_mask|reconstruct)]=-9999
    dest=Path(args.out); dest.parent.mkdir(parents=True,exist_ok=True)
    with rasterio.open(dest,'w',driver='GTiff',height=h,width=w,count=12,dtype='float32',nodata=-9999,crs=m['crs'],transform=Affine(*m['transform']),compress='deflate') as f:
        f.write(out); f.descriptions=BANDS
    stats=dict(
        clear_preserved_frac=float(clear_mask.mean()),
        reconstructed_frac=float(reconstruct.mean()),
        nodata_frac=float((~(clear_mask|reconstruct)).mean()),
        single_date=single_date,
    )
    dest.with_suffix('.json').write_text(json.dumps(dict(target=rows[t],contexts=[rows[i] for i in others],checkpoint=str(args.checkpoint),stats=stats,note='Estimated reflectance over non-clear pixels with valid SAR; no contemporaneous clear truth supplied.'),indent=2))
    print(dest)


if __name__=='__main__': main()
