"""Controlled same-date-target training for a lightweight multi-temporal model."""
import argparse
import hashlib
import json
import os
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
from torch.utils.data import Dataset, DataLoader, RandomSampler

from .collect import BANDS
from .baselines import DSen2CRLite, GLFCRLite, UnCRtainTSLite
from ..metrics import evaluate_batch


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def atomic_checkpoint(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def sample_digest(samples, root):
    """Location-independent hash of the ordered samples and context choices."""
    root = Path(root).resolve()
    rel = lambda p: Path(p).resolve().relative_to(root).as_posix()
    records = [(area, rel(t), rel(d), [rel(c) for c in ctx], gaps, y, x)
               for area, t, d, ctx, gaps, y, x in samples]
    return hashlib.sha256(json.dumps(records, separators=(',', ':')).encode()).hexdigest()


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
    def __init__(self, root, split, patch=256, max_gap=45, contexts=2, min_target_valid=0.90, stride=None, allowed_areas=None):
        self.samples=[]; self.contexts=contexts; self.patch=patch; self.max_gap=max_gap
        self.min_target_valid=min_target_valid; step=stride or patch
        for manifest in sorted(Path(root).glob('*/manifest.json')):
            if allowed_areas is not None and manifest.parent.name not in allowed_areas: continue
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
                for y in range(0,h-patch+1,step):
                    for x in range(0,w-patch+1,step):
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
    def __init__(self,width=24,dropout=0.05):
        super().__init__()
        self.q_enc=block(15,width)   # masked_obs(12) + clear_mask(1) + sar(2)
        self.k_enc=block(16,width)   # ctx_opt(12) + valid(1) + sar(2) + gap(1)
        self.q_proj=nn.Conv2d(width,width,1); self.k_proj=nn.Conv2d(width,width,1)
        self.scale=width**-0.5
        self.fuse=block(width*2+2+1,width); self.down=block(width,width*2)
        self.bottleneck=nn.Sequential(block(width*2,width*3),nn.Dropout2d(dropout))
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


def loss_fn(pred,truth,eval_mask,edge_w=0.1):
    pred,truth,eval_mask=pred.float(),truth.float(),eval_mask.float()
    diff=pred-truth
    spectral=1-F.cosine_similarity(pred,truth,dim=1,eps=1e-6)
    # Interior cloud-only pairs at full and 2x-pooled scales for sharper 10m + 20m texture.
    edge=masked_mean(diff.diff(dim=-1).abs(),eval_mask[...,1:]*eval_mask[...,:-1])
    edge+=masked_mean(diff.diff(dim=-2).abs(),eval_mask[...,1:,:]*eval_mask[...,:-1,:])
    if edge_w>0.1:
        d2=F.avg_pool2d(diff,2); m2=F.avg_pool2d(eval_mask,2)
        edge+=0.5*(masked_mean(d2.diff(dim=-1).abs(),(m2[...,1:]*m2[...,:-1]>0.99).float())
                   +masked_mean(d2.diff(dim=-2).abs(),(m2[...,1:,:]*m2[...,:-1,:]>0.99).float()))
    return masked_mean(torch.sqrt(diff.square()+1e-6),eval_mask)+.2*masked_mean(spectral[:,None],eval_mask)+.1*masked_mean((ndvi_12(pred)-ndvi_12(truth)).abs(),eval_mask)+edge_w*edge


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


def apply_context_cloud_dropout(context, valid, prob=0.5, min_cloud=0.45, max_cloud=0.95, all_drop_prob=0.15):
    """Randomly occlude context frames during training so SAR/spatial fallback is learned."""
    if prob<=0: return context,valid
    bsz,t,_,h,w=context.shape
    device=context.device
    yy=torch.arange(h,device=device,dtype=torch.float32)[:,None]
    xx=torch.arange(w,device=device,dtype=torch.float32)[None,:]
    for bi in range(bsz):
        if random.random()>=prob: continue
        if random.random()<all_drop_prob:
            valid[bi].zero_()
            context[bi].zero_()
            continue
        for ti in range(t):
            frac=random.uniform(min_cloud,max_cloud)
            field=torch.zeros((h,w),device=device,dtype=torch.float32)
            for _ in range(12):
                cy=random.uniform(0,h); cx=random.uniform(0,w)
                ry=random.uniform(h*0.09,h*0.28); rx=random.uniform(w*0.09,w*0.28)
                field+=torch.exp(-(((yy-cy)/ry)**2+((xx-cx)/rx)**2))
            thresh=torch.quantile(field.reshape(-1),1.0-frac)
            keep=(field<thresh).to(valid.dtype)
            valid[bi,ti,0]*=keep
            context[bi,ti]*=keep[None]
    return context,valid


def run(model,loader,device,optimizer=None,single=False,baseline=False,augment=False,edge_w=0.1,step_sched=None,without_sar=False,detailed=False,visual_dir=None,visual_prefix='cloud',context_dropout=0.0):
    if model is not None: model.train(optimizer is not None)
    sums=defaultdict(float); n=0; valid_n=0; aoi_sums=defaultdict(lambda: defaultdict(float)); aoi_n=defaultdict(int)
    bins = {f'{lo}-{lo+20}%': defaultdict(float) for lo in range(0,100,20)}
    clear_abs=0.0; clear_count=0; clear_max=0.0; ssim_total=0.0; ssim_n=0
    if visual_dir is not None:
        visual_dir = Path(visual_dir)
        visual_dir.mkdir(parents=True,exist_ok=True)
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
        elif optimizer is not None and context_dropout>0:
            b['context'],b['valid']=apply_context_cloud_dropout(b['context'],b['valid'],prob=context_dropout)
        if without_sar: b['sar'].zero_()
        with torch.set_grad_enabled(optimizer is not None and not baseline):
            if baseline:
                pred=nearest_clear_baseline(b['observed'],b['cloud'],b['context'],b['valid'],b['delta'])
            else:
                pred=model(*(b[k] for k in ('observed','cloud','sar','context','valid','delta')))
            loss=loss_fn(pred,b['truth'],eval_mask,edge_w=edge_w)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            if optimizer is not None and not baseline:
                optimizer.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
                if step_sched is not None: step_sched.step()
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
                if detailed:
                    # Bin by cloud fraction over valid reference pixels, not by raw donor metadata.
                    ref=b['target_valid']
                    cover=(eval_mask.sum((1,2,3))/ref.sum((1,2,3)).clamp_min(1)).clamp(0,1)
                    clear=ref*(1-b['cloud'])
                    err=(pred-b['truth']).abs()*clear
                    clear_abs+=err.sum().item()
                    clear_count+=int(clear.sum().item())*pred.shape[1]
                    clear_max=max(clear_max,err.max().item())
                    from ..metrics import compute_ssim_map
                    ssim_map=compute_ssim_map(pred,b['truth']).mean(1,keepdim=True)
                    # Only centers with a fully valid cloudy 11x11 window are eligible.
                    interior=F.avg_pool2d(eval_mask,11,stride=1,padding=5,count_include_pad=True)>0.9999
                    interior_count=interior.sum((1,2,3))
                    ssim_values=(ssim_map*interior).sum((1,2,3))/interior_count.clamp_min(1)
                    valid_ssim=interior_count>0
                    ssim_total+=ssim_values[valid_ssim].sum().item()
                    ssim_n+=int(valid_ssim.sum().item())
                    for lo in range(0,100,20):
                        key=f'{lo}-{lo+20}%'
                        frac=cover*100
                        eligible=(frac>=lo)&((frac<lo+20) if lo<80 else (frac<=100))
                        if not eligible.any(): continue
                        pp,tt,mm=pred[eligible],b['truth'][eligible],eval_mask[eligible]
                        cm=cloud_metrics(pp,tt,mm); vn=cm.pop('valid_n')
                        bins[key]['n']+=vn
                        for k,v in cm.items(): bins[key][k]+=v
                        # SSIM over the complete patch (includes preserved and invalid pixels);
                        # explicitly named to avoid implying a cloud-only SSIM score.
                        from ..metrics import compute_ssim
                        bins[key]['whole_patch_SSIM']+=compute_ssim(pp,tt).item()*vn
                        ss=eligible&valid_ssim
                        bins[key]['cloud_interior_SSIM_sum']+=ssim_values[ss].sum().item()
                        bins[key]['cloud_interior_SSIM_n']+=int(ss.sum().item())
                        if visual_dir is not None:
                            dest=visual_dir/f'{visual_prefix}_{lo}_{lo+20}.png'
                            if not dest.exists():
                                j=int(eligible.nonzero()[0].item())
                                save_example(dest,b,pred,j,areas[j] if areas else 'unknown',float(cover[j]))
    out={}
    for k,v in sums.items():
        if k.startswith('cloud_') or k=='ctx_coverage':
            out[k]=v/max(1,valid_n)
        else:
            out[k]=v/n
    if (optimizer is None or baseline) and aoi_n:
        out['per_aoi']={a:{k:v/aoi_n[a] for k,v in aoi_sums[a].items()}|{'n':aoi_n[a]} for a in sorted(aoi_n)}
    if detailed:
        out['cloud_bins']={}
        for key,vals in bins.items():
            n_bin=int(vals.get('n',0)); n_ssim=int(vals.get('cloud_interior_SSIM_n',0))
            row={'n':n_bin}
            if n_bin:
                row.update({k:v/n_bin for k,v in vals.items() if k not in ('n','cloud_interior_SSIM_sum','cloud_interior_SSIM_n')})
                row['cloud_interior_SSIM_n']=n_ssim
                row['cloud_interior_SSIM']=vals['cloud_interior_SSIM_sum']/n_ssim if n_ssim else None
            out['cloud_bins'][key]=row
        out['cloud_interior_SSIM']=ssim_total/ssim_n if ssim_n else None
        out['cloud_interior_SSIM_n']=ssim_n
        out['clear_valid_MAE']=clear_abs/max(1,clear_count)
        out['clear_valid_max_error']=clear_max
    return out


def save_example(dest,b,pred,j,area,coverage):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def rgb(x): return (x.detach().float().cpu().numpy()[[3,2,1]].transpose(1,2,0)*3).clip(0,1)
    fig,axes=plt.subplots(1,7,figsize=(17,3.2))
    panes=[('Cloudy input',rgb(b['observed'][j]),None),
           ('Context 1',rgb(b['context'][j,0]),None),
           ('Context 2',rgb(b['context'][j,min(1,b['context'].shape[1]-1)]),None),
           ('SAR VV',b['sar'][j,0].cpu().numpy(),'gray'),
           ('Prediction',rgb(pred[j]),None),('Clear reference',rgb(b['truth'][j]),None),
           ('Valid cloud MAE',((pred[j]-b['truth'][j]).abs().mean(0)*b['cloud'][j,0]*b['target_valid'][j,0]).cpu().numpy(),'inferno')]
    for ax,(title,img,cmap) in zip(axes,panes):
        ax.imshow(img,cmap=cmap,vmin=0 if cmap else None,vmax=1 if cmap=='gray' else (.2 if cmap else None)); ax.set_title(title); ax.axis('off')
    fig.suptitle(f'{area} | {coverage:.1%} valid-reference cloud coverage | constructed occlusion')
    fig.tight_layout(); fig.savefig(dest,dpi=130,bbox_inches='tight'); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/temporal_pilot'); p.add_argument('--out',required=True)
    p.add_argument('--model',default='temporal_v1',choices=('temporal_v1','temporal_v2','temporal_v3','temporal_v4','temporal_v5','dsen2_cr_lite','glf_cr_lite','uncrtaints_lite'))
    p.add_argument('--epochs',type=int,default=12); p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--workers',type=int,default=2); p.add_argument('--width',type=int,default=32)
    p.add_argument('--patch',type=int,default=256); p.add_argument('--train-stride',type=int,default=0,help='Training crop stride (0 = non-overlapping patch)')
    p.add_argument('--lr',type=float,default=3e-4); p.add_argument('--edge-weight',type=float,default=0.1)
    p.add_argument('--weight-decay',type=float,default=1e-2); p.add_argument('--dropout',type=float,default=0.05)
    p.add_argument('--scheduler',default='none',choices=('none','cosine','onecycle'))
    p.add_argument('--context-erode',type=int,default=0,help='Erode context clear masks by N px to drop cloud-edge haze')
    p.add_argument('--max-gap',type=float,default=45); p.add_argument('--contexts',type=int,default=2)
    p.add_argument('--min-target-valid',type=float,default=0.90)
    p.add_argument('--max-vram-gb',type=float,default=12.0,help='Hard CUDA VRAM cap in GB (<=0 disables)')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--single-date',action='store_true')
    p.add_argument('--without-sar',action='store_true',help='Zero all SAR inputs in train, validation and test')
    p.add_argument('--require-cuda',action='store_true')
    p.add_argument('--train-only',action='store_true',help='Do not evaluate the held-out test split')
    p.add_argument('--eval-only',action='store_true',help='Evaluate the saved best checkpoint without training')
    p.add_argument('--skip-nearest',action='store_true',help='Do not repeat nearest-clear evaluation')
    p.add_argument('--augment',action='store_true',help='Random synchronized H/V flips during training')
    p.add_argument('--context-dropout',type=float,default=0.0,help='Probability of heavy cloud occlusion on training context frames (0-1)')
    p.add_argument('--patience',type=int,default=0,help='Early stopping patience on val cloud_PSNR (0 disables)')
    p.add_argument('--cosine',action='store_true',help='Use CosineAnnealingLR scheduler')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.width%4 or a.width<4 or a.patch<16 or a.patch%4 or a.max_gap<=0 or min(a.epochs,a.batch_size,a.contexts)<1 or not 0<a.min_target_valid<=1: p.error('Invalid model or training dimensions')
    if a.train_only and a.eval_only or a.eval_only and a.resume or a.train_stride<0 or a.context_erode<0 or a.edge_weight<0 or not 0<=a.context_dropout<=1 or a.patience<0:
        p.error('Invalid mode or data parameters')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if a.require_cuda and device.type!='cuda': raise RuntimeError('CUDA is required; refusing CPU fallback')
    if device.type=='cuda' and a.max_vram_gb>0:
        total_gb=torch.cuda.get_device_properties(0).total_memory/1024**3
        frac=min(0.95,max(0.05,a.max_vram_gb/total_gb))
        torch.cuda.set_per_process_memory_fraction(frac,0)
        torch.cuda.reset_peak_memory_stats(0)
        print(f'CUDA VRAM cap: {a.max_vram_gb:.2f} GB / {total_gb:.2f} GB (fraction={frac:.4f})',flush=True)
    sets={s:TemporalDataset(a.data,s,a.patch,a.max_gap,a.contexts,a.min_target_valid,stride=(a.train_stride or a.patch) if s=='train' else a.patch) for s in ('train','val','test')}
    for ds in sets.values(): ds.context_erode=a.context_erode
    areas={s:{r[0] for r in ds.samples} for s,ds in sets.items()}
    if any(areas[s]&areas[t] for s,t in [('train','val'),('train','test'),('val','test')]): raise ValueError('AOI leakage')
    # Identical epoch sample order across architectures, independent of model
    # initialization RNG consumption and DataLoader worker restarts.
    shuffle_rng=torch.Generator()
    loaders={s:DataLoader(ds,batch_size=a.batch_size,
                          sampler=RandomSampler(ds,generator=shuffle_rng) if s=='train' else None,
                          generator=torch.Generator().manual_seed(a.seed),
                          num_workers=a.workers,pin_memory=device.type=='cuda',
                          persistent_workers=a.workers>0 and s=='train') for s,ds in sets.items()}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    last_pt=out/'last.pt'; best_pt=out/'best.pt'
    if best_pt.exists() and not (a.resume or a.eval_only): raise FileExistsError('Use a fresh output directory or pass --resume')
    if a.model=='dsen2_cr_lite':
        model=DSen2CRLite(width=max(32,a.width*2)).to(device)
    elif a.model=='glf_cr_lite':
        model=GLFCRLite(width=max(32,a.width)).to(device)
    elif a.model=='uncrtaints_lite':
        model=UnCRtainTSLite(width=max(32,a.width)).to(device)
    elif a.model=='temporal_v2':
        model=TemporalCloudNetV2(a.width).to(device)
    elif a.model=='temporal_v3':
        model=TemporalCloudNetV3(a.width).to(device)
    elif a.model=='temporal_v4':
        model=TemporalCloudNetV4(a.width,dropout=a.dropout).to(device)
    elif a.model=='temporal_v5':
        model=TemporalCloudNetV5(a.width).to(device)
    else:
        model=TemporalCloudNet(a.width).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    sched_mode='cosine' if (a.cosine and a.scheduler=='none') else a.scheduler
    sched=None
    if sched_mode=='cosine':
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=a.lr*0.03)
    elif sched_mode=='onecycle':
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=a.lr,epochs=a.epochs,steps_per_epoch=max(1,len(loaders['train'])))
    hashes={s:sample_digest(ds.samples,a.data) for s,ds in sets.items()}
    lock=Path(a.data)/'dataset_lock.json'
    lock_hash=hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None
    if lock.exists():
        expected=json.loads(lock.read_text(encoding='utf-8'))['sample_sha256']
        if expected!=hashes: raise ValueError('Dataset samples differ from frozen protocol')
    config=vars(a)|{'device':str(device),'bands':list(BANDS),'counts':{s:len(ds) for s,ds in sets.items()},'areas':{s:sorted(v) for s,v in areas.items()},'sample_sha256':hashes,'dataset_lock_sha256':lock_hash,'parameters':sum(p.numel() for p in model.parameters())}
    start_ep=0; best=-float('inf'); history=[]; stale=0
    compatibility=('model','width','patch','max_gap','contexts','min_target_valid','single_date','without_sar','train_stride','context_erode','edge_weight','dropout','scheduler','cosine','epochs','batch_size','lr','weight_decay','augment','context_dropout','seed','sample_sha256','dataset_lock_sha256')
    def check_config(previous):
        for key in compatibility:
            if previous.get(key)!=config.get(key):
                raise ValueError(f'Checkpoint mismatch for {key}: {previous.get(key)} vs {config.get(key)}')
    if a.eval_only:
        ck=torch.load(best_pt,map_location=device,weights_only=True)
        check_config(ck['config'])
        start_ep=a.epochs
    elif a.resume:
        if not last_pt.exists(): raise FileNotFoundError(f'--resume requires {last_pt}')
        ck=torch.load(last_pt,map_location=device,weights_only=False)
        check_config(ck['config'])
        model.load_state_dict(ck['state']); opt.load_state_dict(ck['optimizer'])
        if sched is not None:
            if ck.get('scheduler') is None: raise ValueError('Checkpoint lacks scheduler state')
            sched.load_state_dict(ck['scheduler'])
        if 'rng' in ck:
            random.setstate(ck['rng']['python']); np.random.set_state(ck['rng']['numpy'])
            torch.set_rng_state(ck['rng']['torch'].cpu())
            if device.type=='cuda' and ck['rng']['cuda'] is not None:
                torch.cuda.set_rng_state(ck['rng']['cuda'].cpu())
        start_ep=ck['epoch']; best=ck['best']; history=ck['history']
        print(f'Resumed from epoch {start_ep} (best cloud_PSNR={best:.3f})',flush=True)
    else:
        atomic_json(out/'config.json',config); print(config,flush=True)
        atomic_json(out/'sample_manifest.json',{s:ds.samples for s,ds in sets.items()})
        if lock.exists(): atomic_json(out/'dataset_lock.json',json.loads(lock.read_text(encoding='utf-8')))
    for ep in range(start_ep,a.epochs):
        t0=time.perf_counter()
        shuffle_rng.manual_seed(a.seed+ep)
        tr=run(model,loaders['train'],device,opt,a.single_date,augment=a.augment,edge_w=a.edge_weight,step_sched=sched if sched_mode=='onecycle' else None,without_sar=a.without_sar,context_dropout=a.context_dropout)
        val=run(model,loaders['val'],device,single=a.single_date,edge_w=a.edge_weight,without_sar=a.without_sar)
        if sched is not None and sched_mode=='cosine': sched.step()
        elapsed=time.perf_counter()-t0
        peak_gb=torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else 0.0
        history.append(dict(epoch=ep+1,seconds=round(elapsed,2),peak_vram_gb=round(peak_gb,3),train=tr,val=val))
        atomic_json(out/'history.json',history)
        print(history[-1],flush=True)
        if val['cloud_PSNR']>best:
            best=val['cloud_PSNR']; stale=0; atomic_checkpoint(best_pt,{'state':model.state_dict(),'config':config})
        else:
            stale+=1
        atomic_checkpoint(last_pt,{'state':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict() if sched else None,'epoch':ep+1,'best':best,'history':history,'config':config,'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state() if device.type=='cuda' else None}})
        if a.patience>0 and stale>=a.patience:
            print(f'Early stopping at epoch {ep+1} after {stale} epochs without val improvement (best={best:.3f})',flush=True)
            break
    if a.train_only:
        winner=max(history,key=lambda row: row['val']['cloud_PSNR'])
        atomic_json(out/'validation_summary.json',{'best_epoch':winner['epoch'],'best_val_cloud_PSNR':winner['val']['cloud_PSNR'],'epochs_completed':len(history),'sample_sha256':hashes})
        return
    model.load_state_dict(torch.load(best_pt,map_location=device,weights_only=True)['state'])
    test=run(model,loaders['test'],device,single=a.single_date,without_sar=a.without_sar,detailed=True,visual_dir=out)
    if not a.skip_nearest:
        test['nearest_clear_baseline']=run(None,loaders['test'],device,baseline=True,detailed=True,visual_dir=out,visual_prefix='nearest')
    test['sample_sha256']=hashes
    test['peak_vram_gb']=round(torch.cuda.max_memory_allocated(device)/1024**3,3) if device.type=='cuda' else 0.0
    training_history=json.loads((out/'history.json').read_text(encoding='utf-8'))
    test['parameters']=config['parameters']
    test['train_peak_vram_gb']=max(row['peak_vram_gb'] for row in training_history)
    test['training_seconds']=round(sum(row['seconds'] for row in training_history),2)
    # Warmed-up single-patch inference latency (ms)
    sample_b=next(iter(loaders['test']))
    sb={k:v[:1].to(device) for k,v in sample_b.items() if torch.is_tensor(v)}
    if a.single_date: sb['valid'].zero_(); sb['context'].zero_()
    if a.without_sar: sb['sar'].zero_()
    with torch.no_grad():
        for _ in range(2): model(*(sb[k] for k in ('observed','cloud','sar','context','valid','delta')))
        if device.type=='cuda': torch.cuda.synchronize()
        t_inf=time.perf_counter()
        for _ in range(5): model(*(sb[k] for k in ('observed','cloud','sar','context','valid','delta')))
        if device.type=='cuda': torch.cuda.synchronize()
        test['infer_ms']=round((time.perf_counter()-t_inf)*1000/5,2)
    atomic_json(out/'test.json',test); print(test,flush=True)


if __name__=='__main__': main()
