"""Controlled same-date-target training for a lightweight multi-temporal model."""
import argparse
import json
import random
import time
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from .collect import BANDS
from .baselines import DSen2CRLite, UnCRtainTSLite
from ..metrics import evaluate_batch


@lru_cache(maxsize=64)
def load_frame(path):
    with np.load(path) as z: return {k:z[k] for k in z.files}


def day(row): return datetime.fromisoformat(row['date']).timestamp()/86400


def select_contexts(rows, t, exclude, max_gap, contexts, clear_scores=None):
    """Rank neighboring dates with >0 clear coverage by clear fraction / temporal distance."""
    candidates=[]
    for i,r in enumerate(rows):
        if i in exclude: continue
        gap=abs(day(r)-day(rows[t]))
        if not 0<gap<=max_gap: continue
        cfrac=float(clear_scores[i]) if clear_scores is not None else float(r.get('clear',0.0))
        if cfrac<=0.0: continue
        score=cfrac/(1.0+gap/max_gap)
        candidates.append((score,cfrac,-gap,i))
    candidates.sort(reverse=True)
    return [c[3] for c in candidates[:contexts]]


class TemporalDataset(Dataset):
    """Real cloud pixels transplanted onto a clear target, without target leakage.

    Context dates are distinct from clear target and cloud donor. Both sides of
    the target date are allowed (retrospective reconstruction). No future-only
    product claims are made. Held-out AOIs use the same protocol.
    """
    def __init__(self, root, split, patch=256, max_gap=45, contexts=2, min_target_valid=0.90):
        self.samples=[]; self.contexts=contexts; self.patch=patch; self.max_gap=max_gap
        self.min_target_valid=min_target_valid
        for manifest in sorted(Path(root).glob('*/manifest.json')):
            m=json.loads(manifest.read_text()); rows=m['dates']
            if m['split']!=split: continue
            if m['bands']!=list(BANDS): raise ValueError(f'Unexpected bands: {manifest}')
            paths=[str(manifest.parent/r['file']) for r in rows]
            masks=[]
            for path in paths:
                with np.load(path) as z: masks.append((z['clear'],z['cloud'],z['sar_valid']))
            h,w=masks[0][0].shape
            for t,target in enumerate(rows):
                if target['clear']<.05: continue
                donors=[d for d,r in enumerate(rows) if d!=t and 0<abs(day(r)-day(target))<=max_gap and r['cloud']>.05]
                if not donors: continue
                for y in range(0,h-patch+1,patch):
                    for x in range(0,w-patch+1,patch):
                        sl=np.s_[y:y+patch,x:x+patch]
                        t_valid=masks[t][0][sl]&masks[t][2][sl]
                        if t_valid.mean()<min_target_valid: continue
                        patch_clear=[float(masks[i][0][sl].mean()) for i in range(len(rows))]
                        for d in donors:
                            cloud=masks[d][1][sl]
                            if not .10<=cloud.mean()<=.95: continue
                            if (t_valid&cloud).mean()<0.05: continue
                            other=select_contexts(rows,t,{t,d},max_gap,contexts,patch_clear)
                            if len(other)<contexts: continue
                            deltas=[(day(rows[i])-day(target))/max_gap for i in other]
                            self.samples.append((m['area'],paths[t],paths[d],[paths[i] for i in other],deltas,y,x))
        if not self.samples: raise RuntimeError(f'No usable {split} samples in {root}. Collect more dates or areas.')

    def __len__(self): return len(self.samples)

    def __getitem__(self,i):
        area,tp,dp,cp,deltas,y,x=self.samples[i]; p=self.patch
        sl=np.s_[...,y:y+p,x:x+p]
        target,donor=load_frame(tp),load_frame(dp)
        truth=target['optical'][sl].astype(np.float32)
        target_valid=(target['clear'][sl]&target['sar_valid'][sl])[None].astype(np.float32)
        cloud=donor['cloud'][sl][None]
        observed=np.where(cloud,donor['optical'][sl],truth).astype(np.float32)
        frames=[load_frame(path) for path in cp]
        valid=np.stack([f['clear'][sl] for f in frames])[:,None]
        if getattr(self,'context_erode',0)>0:
            k=2*self.context_erode+1
            vt=torch.from_numpy(valid.astype(np.float32))
            vt=1.0-F.max_pool2d(1.0-vt,k,stride=1,padding=self.context_erode)
            valid=vt.numpy()>0.5
        context=np.stack([f['optical'][sl] for f in frames]).astype(np.float32)*valid
        return dict(observed=observed,cloud=cloud.astype(np.float32),target_valid=target_valid,truth=truth,
                    sar=target['sar'][sl].astype(np.float32),context=context,
                    valid=valid.astype(np.float32),delta=np.array(deltas,np.float32),area=area)


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())


class TemporalCloudNet(nn.Module):
    """Mask-aware shared optical encoder, per-pixel scalar temporal weighting, SAR U-Net."""
    def __init__(self,width=32):
        super().__init__(); self.encoder=block(14,width); self.score=nn.Conv2d(width,1,1)
        self.fuse=block(2*width+2+1,width); self.down=block(width,width*2)
        self.bottleneck=block(width*2,width*3); self.up1=block(width*5,width*2)
        self.up2=block(width*3,width); self.head=nn.Conv2d(width,12,1)

    def forward(self, observed,cloud,sar,context,valid,delta):
        b,t,c,h,w=context.shape
        # Zero cloudy pixels inside encoder input so donor-date ground cannot leak in.
        target=self.encoder(torch.cat((observed*(1-cloud),1-cloud,torch.zeros_like(cloud)),dim=1))
        gaps=delta[:,:,None,None,None].expand(-1,-1,1,h,w)
        features=self.encoder(torch.cat((context*valid,valid,gaps),dim=2).reshape(b*t,14,h,w))
        logits=self.score(features).reshape(b,t,1,h,w)-2*gaps.abs()
        weights=torch.softmax(logits.masked_fill(valid==0,-1e4),dim=1)*valid
        weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-6)
        context_f=(features.reshape(b,t,-1,h,w)*weights).sum(1)
        available=valid.amax(1)
        x=self.fuse(torch.cat((target,context_f,sar,available),dim=1))
        y=self.down(F.avg_pool2d(x,2)); z=self.bottleneck(F.avg_pool2d(y,2))
        y2=self.up1(torch.cat((F.interpolate(z,size=y.shape[-2:],mode='bilinear',align_corners=False),y),1))
        x2=self.up2(torch.cat((F.interpolate(y2,size=x.shape[-2:],mode='bilinear',align_corners=False),x),1))
        pred=torch.sigmoid(self.head(x2))
        return observed*(1-cloud)+pred*cloud


class TemporalCloudNetV2(nn.Module):
    """Target-conditioned temporal Q-K weighting + SAR U-Net + weighted-context residual skip."""
    def __init__(self,width=48):
        super().__init__()
        self.q_enc=block(15,width)   # masked_obs(12) + clear_mask(1) + sar(2)
        self.k_enc=block(16,width)   # ctx_opt(12) + valid(1) + sar(2) + gap(1)
        self.q_proj=nn.Conv2d(width,width,1); self.k_proj=nn.Conv2d(width,width,1)
        self.scale=width**-0.5
        self.fuse=block(width*2+2+1,width); self.down=block(width,width*2)
        self.bottleneck=block(width*2,width*3); self.up1=block(width*5,width*2)
        self.up2=block(width*3,width); self.head=nn.Conv2d(width,12,1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, observed,cloud,sar,context,valid,delta):
        b,t,c,h,w=context.shape
        q_feat=self.q_enc(torch.cat((observed*(1-cloud),1-cloud,sar),dim=1))
        sar_rep=sar.unsqueeze(1).expand(-1,t,-1,-1,-1)
        gaps=delta[:,:,None,None,None].expand(-1,-1,1,h,w)
        k_flat=self.k_enc(torch.cat((context*valid,valid,sar_rep,gaps),dim=2).reshape(b*t,16,h,w))
        k_feat=k_flat.reshape(b,t,-1,h,w)
        q=self.q_proj(q_feat).unsqueeze(1); k=self.k_proj(k_flat).reshape(b,t,-1,h,w)
        logits=(q*k).sum(dim=2,keepdim=True)*self.scale-2*gaps.abs()
        weights=torch.softmax(logits.masked_fill(valid==0,-1e4),dim=1)*valid
        weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-6)
        ctx_feat=(k_feat*weights).sum(1)
        ctx_prior=(context*weights).sum(1)
        available=valid.amax(1)
        x=self.fuse(torch.cat((q_feat,ctx_feat,sar,available),dim=1))
        y=self.down(F.avg_pool2d(x,2)); z=self.bottleneck(F.avg_pool2d(y,2))
        y2=self.up1(torch.cat((F.interpolate(z,size=y.shape[-2:],mode='bilinear',align_corners=False),y),1))
        x2=self.up2(torch.cat((F.interpolate(y2,size=x.shape[-2:],mode='bilinear',align_corners=False),x),1))
        raw=ctx_prior*available+self.head(x2)
        pred=raw+(raw.clamp(0,1)-raw).detach()
        return observed*(1-cloud)+pred*cloud


class SEBlock(nn.Module):
    def __init__(self,ch,r=8):
        super().__init__()
        m=max(4,ch//r)
        self.fc=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(ch,m,1),nn.SiLU(),nn.Conv2d(m,ch,1),nn.Sigmoid())
    def forward(self,x): return x*self.fc(x)


class TemporalCloudNetV3(nn.Module):
    """Target-conditioned Q-K temporal weighting + SE U-Net + learned soft context blend."""
    def __init__(self,width=32):
        super().__init__()
        self.q_enc=block(15,width)   # masked_obs(12) + clear_mask(1) + sar(2)
        self.k_enc=block(16,width)   # ctx_opt(12) + valid(1) + sar(2) + gap(1)
        self.q_proj=nn.Conv2d(width,width,1); self.k_proj=nn.Conv2d(width,width,1)
        self.scale=width**-0.5
        self.fuse=block(width*2+2+1,width); self.down=block(width,width*2)
        self.bottleneck=nn.Sequential(block(width*2,width*3),nn.Dropout2d(0.1))
        self.up1=nn.Sequential(block(width*5,width*2),SEBlock(width*2))
        self.up2=nn.Sequential(block(width*3,width),SEBlock(width))
        self.skip_res=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.head=nn.Conv2d(width,12,1)
        self.alpha_head=nn.Sequential(nn.Conv2d(width,1,3,padding=1),nn.Sigmoid())

    def forward(self, observed,cloud,sar,context,valid,delta):
        b,t,c,h,w=context.shape
        q_feat=self.q_enc(torch.cat((observed*(1-cloud),1-cloud,sar),dim=1))
        sar_rep=sar.unsqueeze(1).expand(-1,t,-1,-1,-1)
        gaps=delta[:,:,None,None,None].expand(-1,-1,1,h,w)
        k_flat=self.k_enc(torch.cat((context*valid,valid,sar_rep,gaps),dim=2).reshape(b*t,16,h,w))
        k_feat=k_flat.reshape(b,t,-1,h,w)
        q=self.q_proj(q_feat).unsqueeze(1); k=self.k_proj(k_flat).reshape(b,t,-1,h,w)
        logits=(q*k).sum(dim=2,keepdim=True)*self.scale-2*gaps.abs()
        weights=torch.softmax(logits.masked_fill(valid==0,-1e4),dim=1)*valid
        weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-6)
        ctx_feat=(k_feat*weights).sum(1)
        ctx_prior=(context*weights).sum(1)
        available=valid.amax(1)
        x=self.fuse(torch.cat((q_feat,ctx_feat,sar,available),dim=1))
        y=self.down(F.avg_pool2d(x,2)); z=self.bottleneck(F.avg_pool2d(y,2))
        y2=self.up1(torch.cat((F.interpolate(z,size=y.shape[-2:],mode='bilinear',align_corners=False),y),1))
        x2=self.up2(torch.cat((F.interpolate(y2,size=x.shape[-2:],mode='bilinear',align_corners=False),x),1))
        net_pred=torch.sigmoid(self.head(x2))
        alpha=self.alpha_head(x2)*available
        pred=alpha*ctx_prior+(1-alpha)*net_pred
        return observed*(1-cloud)+pred*cloud


class TemporalCloudNetV4(nn.Module):
    """Target-conditioned Q-K weighting + multi-scale SE U-Net (no raw ctx_prior shortcut)."""
    def __init__(self,width=24):
        super().__init__()
        self.q_enc=block(15,width)   # masked_obs(12) + clear_mask(1) + sar(2)
        self.k_enc=block(16,width)   # ctx_opt(12) + valid(1) + sar(2) + gap(1)
        self.q_proj=nn.Conv2d(width,width,1); self.k_proj=nn.Conv2d(width,width,1)
        self.scale=width**-0.5
        self.fuse=block(width*2+2+1,width); self.down=block(width,width*2)
        self.bottleneck=nn.Sequential(block(width*2,width*3),nn.Dropout2d(0.05))
        self.up1=nn.Sequential(block(width*5,width*2),SEBlock(width*2))
        self.up2=nn.Sequential(block(width*3,width),SEBlock(width))
        self.skip_res=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.head=nn.Conv2d(width,12,1)

    def forward(self, observed,cloud,sar,context,valid,delta):
        b,t,c,h,w=context.shape
        q_feat=self.q_enc(torch.cat((observed*(1-cloud),1-cloud,sar),dim=1))
        sar_rep=sar.unsqueeze(1).expand(-1,t,-1,-1,-1)
        gaps=delta[:,:,None,None,None].expand(-1,-1,1,h,w)
        k_flat=self.k_enc(torch.cat((context*valid,valid,sar_rep,gaps),dim=2).reshape(b*t,16,h,w))
        k_feat=k_flat.reshape(b,t,-1,h,w)
        q=self.q_proj(q_feat).unsqueeze(1); k=self.k_proj(k_flat).reshape(b,t,-1,h,w)
        logits=(q*k).sum(dim=2,keepdim=True)*self.scale-2*gaps.abs()
        weights=torch.softmax(logits.masked_fill(valid==0,-1e4),dim=1)*valid
        weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-6)
        ctx_feat=(k_feat*weights).sum(1)
        available=valid.amax(1)
        x=self.fuse(torch.cat((q_feat,ctx_feat,sar,available),dim=1))
        y=self.down(F.avg_pool2d(x,2)); z=self.bottleneck(F.avg_pool2d(y,2))
        y2=self.up1(torch.cat((F.interpolate(z,size=y.shape[-2:],mode='bilinear',align_corners=False),y),1))
        x2=self.up2(torch.cat((F.interpolate(y2,size=x.shape[-2:],mode='bilinear',align_corners=False),x),1))
        pred=torch.sigmoid(self.head(x2+0.2*self.skip_res(x)))
        return observed*(1-cloud)+pred*cloud


class TemporalCloudNetV5(nn.Module):
    """Full-resolution Q-K temporal fusion + SE-ResNet decoder (no downsampling blur)."""
    def __init__(self,width=28):
        super().__init__()
        self.q_enc=nn.Sequential(
            nn.Conv2d(15,width,3,padding=1),nn.GroupNorm(4,width),nn.GELU(),
            nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(4,width),nn.GELU(),
        )
        self.k_enc=nn.Sequential(
            nn.Conv2d(16,width,3,padding=1),nn.GroupNorm(4,width),nn.GELU(),
            nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(4,width),nn.GELU(),
        )
        self.q_proj=nn.Conv2d(width,width,1); self.k_proj=nn.Conv2d(width,width,1)
        self.scale=width**-0.5
        self.fuse=nn.Sequential(
            nn.Conv2d(width*2+3,width,3,padding=1),nn.GroupNorm(4,width),nn.GELU(),
        )
        self.res=nn.Sequential(
            nn.Conv2d(width,width,3,padding=1),nn.GELU(),nn.Conv2d(width,width,3,padding=1),SEBlock(width),
        )
        self.res2=nn.Sequential(
            nn.Conv2d(width,width,3,padding=1),nn.GELU(),nn.Conv2d(width,width,3,padding=1),SEBlock(width),
        )
        self.res3=nn.Sequential(
            nn.Conv2d(width,width,3,padding=1),nn.GELU(),nn.Conv2d(width,width,3,padding=1),SEBlock(width),
        )
        self.head=nn.Conv2d(width,12,1)

    def forward(self, observed,cloud,sar,context,valid,delta):
        b,t,c,h,w=context.shape
        q_feat=self.q_enc(torch.cat((observed*(1-cloud),1-cloud,sar),dim=1))
        sar_rep=sar.unsqueeze(1).expand(-1,t,-1,-1,-1)
        gaps=delta[:,:,None,None,None].expand(-1,-1,1,h,w)
        k_flat=self.k_enc(torch.cat((context*valid,valid,sar_rep,gaps),dim=2).reshape(b*t,16,h,w))
        k_feat=k_flat.reshape(b,t,-1,h,w)
        q=self.q_proj(q_feat).unsqueeze(1); k=self.k_proj(k_flat).reshape(b,t,-1,h,w)
        logits=(q*k).sum(dim=2,keepdim=True)*self.scale-2*gaps.abs()
        weights=torch.softmax(logits.masked_fill(valid==0,-1e4),dim=1)*valid
        weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-6)
        ctx_feat=(k_feat*weights).sum(1)
        available=valid.amax(1)
        x=self.fuse(torch.cat((q_feat,ctx_feat,sar,available),dim=1))
        x=x+0.1*self.res(x)
        x=x+0.1*self.res2(x)
        x=x+0.1*self.res3(x)
        pred=torch.sigmoid(self.head(x))
        return observed*(1-cloud)+pred*cloud


def nearest_clear_baseline(observed,cloud,context,valid,delta):
    """Non-learned temporal baseline: copy closest valid context pixel (else keep observed)."""
    b,t,c,h,w=context.shape
    gaps=delta.abs()[:,:,None,None,None].expand(-1,-1,1,h,w)
    dist=torch.where(valid>0,gaps,torch.full_like(gaps,1e9))
    idx=dist.argmin(dim=1,keepdim=True)
    best_valid=valid.gather(1,idx).squeeze(1)
    best_ctx=context.gather(1,idx.expand(-1,-1,c,-1,-1)).squeeze(1)
    fill=torch.where(best_valid>0,best_ctx,observed)
    return observed*(1-cloud)+fill*cloud


def masked_mean(x,mask):
    mask=mask.expand_as(x); return (x*mask).sum()/mask.sum().clamp_min(1)


def ndvi_12(x):
    return (x[:,7:8]-x[:,3:4])/(x[:,7:8]+x[:,3:4]+1e-6)


def loss_fn(pred,truth,eval_mask):
    pred,truth,eval_mask=pred.float(),truth.float(),eval_mask.float()
    diff=pred-truth
    spectral=1-F.cosine_similarity(pred,truth,dim=1,eps=1e-6)
    # Interior cloud-only pairs so boundary transitions do not halve gradient weights.
    edge=masked_mean(diff.diff(dim=-1).abs(),eval_mask[...,1:]*eval_mask[...,:-1])
    edge+=masked_mean(diff.diff(dim=-2).abs(),eval_mask[...,1:,:]*eval_mask[...,:-1,:])
    return masked_mean(torch.sqrt(diff.square()+1e-6),eval_mask)+.2*masked_mean(spectral[:,None],eval_mask)+.1*masked_mean((ndvi_12(pred)-ndvi_12(truth)).abs(),eval_mask)+.1*edge


def cloud_metrics(pred,truth,eval_mask):
    mask=eval_mask.expand_as(pred); has_px=(eval_mask.sum((1,2,3))>0)
    if not has_px.any():
        return dict(cloud_PSNR=0.0,cloud_MAE=0.0,cloud_SAM=0.0,cloud_NDVI_Err=0.0,valid_n=0)
    den=mask.sum((1,2,3)).clamp_min(1)
    err=pred-truth
    mse=(err.square()*mask).sum((1,2,3))/den
    psnr=((-10*torch.log10(mse.clamp_min(1e-10)))*has_px).sum().item()
    mae=(((err.abs()*mask).sum((1,2,3))/den)*has_px).sum().item()
    m1=eval_mask; den1=m1.sum((1,2,3)).clamp_min(1)
    cos=F.cosine_similarity(pred,truth,dim=1,eps=1e-8).clamp(-1+1e-7,1-1e-7)
    sam_deg=(((torch.acos(cos)[:,None]*(180.0/np.pi)*m1).sum((1,2,3))/den1)*has_px).sum().item()
    ndvi_err=(((ndvi_12(pred)-ndvi_12(truth)).abs()*m1).sum((1,2,3))/den1*has_px).sum().item()
    return dict(cloud_PSNR=psnr,cloud_MAE=mae,cloud_SAM=sam_deg,cloud_NDVI_Err=ndvi_err,valid_n=int(has_px.sum().item()))


def run(model,loader,device,optimizer=None,single=False,baseline=False,augment=False):
    if model is not None: model.train(optimizer is not None)
    sums=defaultdict(float); n=0; valid_n=0; aoi_sums=defaultdict(lambda: defaultdict(float)); aoi_n=defaultdict(int)
    for batch in loader:
        areas=batch.pop('area',None)
        b={k:v.to(device) for k,v in batch.items() if torch.is_tensor(v)}
        if augment and optimizer is not None:
            if random.random()<0.5:
                for k in ('observed','cloud','target_valid','truth','sar','context','valid'):
                    b[k]=torch.flip(b[k],dims=[-1])
            if random.random()<0.5:
                for k in ('observed','cloud','target_valid','truth','sar','context','valid'):
                    b[k]=torch.flip(b[k],dims=[-2])
        eval_mask=b['cloud']*b.get('target_valid',torch.ones_like(b['cloud']))
        if single: b['valid'].zero_(); b['context'].zero_()
        with torch.set_grad_enabled(optimizer is not None and not baseline):
            if baseline:
                pred=nearest_clear_baseline(b['observed'],b['cloud'],b['context'],b['valid'],b['delta'])
            else:
                pred=model(*(b[k] for k in ('observed','cloud','sar','context','valid','delta')))
            loss=loss_fn(pred,b['truth'],eval_mask)
            if optimizer is not None and not baseline:
                optimizer.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
        count=len(pred); n+=count; sums['loss']+=loss.item()*count
        if optimizer is None or baseline:
            with torch.no_grad():
                for k,v in evaluate_batch(pred,b['truth']).items(): sums[k]+=v*count
                cm_all=cloud_metrics(pred,b['truth'],eval_mask)
                valid_n+=cm_all.pop('valid_n')
                for k,v in cm_all.items(): sums[k]+=v
                ctx_cov=(b['valid'].amax(1)*eval_mask).sum((1,2,3))/eval_mask.sum((1,2,3)).clamp_min(1)
                sums['ctx_coverage']+=(ctx_cov*(eval_mask.sum((1,2,3))>0)).sum().item()
                if areas is not None:
                    for j,a in enumerate(areas):
                        cm=cloud_metrics(pred[j:j+1],b['truth'][j:j+1],eval_mask[j:j+1])
                        vn=cm.pop('valid_n')
                        if vn:
                            for k,v in cm.items(): aoi_sums[a][k]+=v
                            aoi_n[a]+=vn
    out={}
    for k,v in sums.items():
        if k.startswith('cloud_') or k=='ctx_coverage':
            out[k]=v/max(1,valid_n)
        else:
            out[k]=v/n
    if (optimizer is None or baseline) and aoi_n:
        out['per_aoi']={a:{k:v/aoi_n[a] for k,v in aoi_sums[a].items()}|{'n':aoi_n[a]} for a in sorted(aoi_n)}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/temporal_pilot'); p.add_argument('--out',required=True)
    p.add_argument('--model',default='temporal_v1',choices=('temporal_v1','temporal_v2','temporal_v3','temporal_v4','temporal_v5','dsen2_cr_lite','uncrtaints_lite'))
    p.add_argument('--epochs',type=int,default=12); p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--workers',type=int,default=2); p.add_argument('--width',type=int,default=32)
    p.add_argument('--patch',type=int,default=256); p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--weight-decay',type=float,default=1e-2)
    p.add_argument('--context-erode',type=int,default=0,help='Erode context clear masks by N px to drop cloud-edge haze')
    p.add_argument('--max-gap',type=float,default=45); p.add_argument('--contexts',type=int,default=2)
    p.add_argument('--min-target-valid',type=float,default=0.90)
    p.add_argument('--max-vram-gb',type=float,default=12.0,help='Hard CUDA VRAM cap in GB (<=0 disables)')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--single-date',action='store_true')
    p.add_argument('--augment',action='store_true',help='Random synchronized H/V flips during training')
    p.add_argument('--cosine',action='store_true',help='Use CosineAnnealingLR scheduler')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.width%4 or a.width<4 or a.patch<16 or a.patch%4 or a.max_gap<=0 or min(a.epochs,a.batch_size,a.contexts)<1 or not 0<a.min_target_valid<=1: p.error('Invalid model or training dimensions')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda' and a.max_vram_gb>0:
        total_gb=torch.cuda.get_device_properties(0).total_memory/1024**3
        frac=min(0.95,max(0.05,a.max_vram_gb/total_gb))
        torch.cuda.set_per_process_memory_fraction(frac,0)
        torch.cuda.reset_peak_memory_stats(0)
        print(f'CUDA VRAM cap: {a.max_vram_gb:.2f} GB / {total_gb:.2f} GB (fraction={frac:.4f})',flush=True)
    sets={s:TemporalDataset(a.data,s,a.patch,a.max_gap,a.contexts,a.min_target_valid) for s in ('train','val','test')}
    sets['train'].context_erode=a.context_erode
    areas={s:{r[0] for r in ds.samples} for s,ds in sets.items()}
    if any(areas[s]&areas[t] for s,t in [('train','val'),('train','test'),('val','test')]): raise ValueError('AOI leakage')
    loaders={s:DataLoader(ds,batch_size=a.batch_size,shuffle=s=='train',num_workers=a.workers,pin_memory=device.type=='cuda') for s,ds in sets.items()}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    last_pt=out/'last.pt'; best_pt=out/'best.pt'
    if best_pt.exists() and not a.resume: raise FileExistsError('Use a fresh output directory or pass --resume')
    if a.model=='dsen2_cr_lite':
        model=DSen2CRLite(width=max(32,a.width*2)).to(device)
    elif a.model=='uncrtaints_lite':
        model=UnCRtainTSLite(width=max(32,a.width)).to(device)
    elif a.model=='temporal_v2':
        model=TemporalCloudNetV2(a.width).to(device)
    elif a.model=='temporal_v3':
        model=TemporalCloudNetV3(a.width).to(device)
    elif a.model=='temporal_v4':
        model=TemporalCloudNetV4(a.width).to(device)
    elif a.model=='temporal_v5':
        model=TemporalCloudNetV5(a.width).to(device)
    else:
        model=TemporalCloudNet(a.width).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=a.lr*0.03) if a.cosine else None
    config=vars(a)|{'device':str(device),'bands':list(BANDS),'counts':{s:len(ds) for s,ds in sets.items()},'areas':{s:sorted(v) for s,v in areas.items()}}
    start_ep=0; best=-float('inf'); history=[]
    if a.resume:
        if not last_pt.exists(): raise FileNotFoundError(f'--resume requires {last_pt}')
        ck=torch.load(last_pt,map_location=device,weights_only=False)
        for key in ('data','model','width','patch','max_gap','contexts','min_target_valid','single_date'):
            if ck['config'].get(key)!=config.get(key):
                raise ValueError(f'Resume mismatch for {key}: checkpoint={ck["config"].get(key)} vs cli={config.get(key)}')
        model.load_state_dict(ck['state']); opt.load_state_dict(ck['optimizer'])
        start_ep=ck['epoch']; best=ck['best']; history=ck['history']
        print(f'Resumed from epoch {start_ep} (best cloud_PSNR={best:.3f})',flush=True)
    else:
        (out/'config.json').write_text(json.dumps(config,indent=2)); print(config,flush=True)
        (out/'sample_manifest.json').write_text(json.dumps({s:ds.samples for s,ds in sets.items()},indent=2))
    for ep in range(start_ep,a.epochs):
        t0=time.perf_counter()
        tr=run(model,loaders['train'],device,opt,a.single_date,augment=a.augment); val=run(model,loaders['val'],device,single=a.single_date)
        if sched is not None: sched.step()
        elapsed=time.perf_counter()-t0
        peak_gb=torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else 0.0
        history.append(dict(epoch=ep+1,seconds=round(elapsed,2),peak_vram_gb=round(peak_gb,3),train=tr,val=val))
        (out/'history.json').write_text(json.dumps(history,indent=2))
        print(history[-1],flush=True)
        if val['cloud_PSNR']>best:
            best=val['cloud_PSNR']; torch.save({'state':model.state_dict(),'config':config},best_pt)
        torch.save({'state':model.state_dict(),'optimizer':opt.state_dict(),'epoch':ep+1,'best':best,'history':history,'config':config},last_pt)
    model.load_state_dict(torch.load(best_pt,map_location=device,weights_only=True)['state'])
    test=run(model,loaders['test'],device,single=a.single_date)
    test['nearest_clear_baseline']=run(None,loaders['test'],device,baseline=True)
    test['peak_vram_gb']=round(torch.cuda.max_memory_allocated(device)/1024**3,3) if device.type=='cuda' else 0.0
    # Warmed-up single-patch inference latency (ms)
    sample_b=next(iter(loaders['test']))
    sb={k:v[:1].to(device) for k,v in sample_b.items() if torch.is_tensor(v)}
    if a.single_date: sb['valid'].zero_(); sb['context'].zero_()
    with torch.no_grad():
        for _ in range(2): model(*(sb[k] for k in ('observed','cloud','sar','context','valid','delta')))
        if device.type=='cuda': torch.cuda.synchronize()
        t_inf=time.perf_counter()
        for _ in range(5): model(*(sb[k] for k in ('observed','cloud','sar','context','valid','delta')))
        if device.type=='cuda': torch.cuda.synchronize()
        test['infer_ms']=round((time.perf_counter()-t_inf)*1000/5,2)
    (out/'test.json').write_text(json.dumps(test,indent=2)); print(test,flush=True)


if __name__=='__main__': main()
