"""Fast offline end-to-end check; generated arrays are NOT satellite data."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import rasterio
from torch.utils.data import DataLoader

from .collect import BANDS,grid
from .train import TemporalDataset,TemporalCloudNet,run
from .predict import main as predict


def main():
    torch.set_num_threads(2); torch.manual_seed(42)
    rng=np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as root:
        for split in ('train','val','test'):
            folder=Path(root)/split; folder.mkdir(); rows=[]
            for i in range(4):
                cloud=np.zeros((32,32),bool)
                if i==1: cloud[:16]=True
                clear=~cloud; optical=rng.uniform(.1,.8,(12,32,32)).astype(np.float32)
                np.savez(folder/f'{i}.npz',optical=optical,sar=rng.random((2,32,32),dtype=np.float32),clear=clear,cloud=cloud,sar_valid=np.ones_like(clear))
                rows.append(dict(file=f'{i}.npz',date=f'2025-07-{i*5+1:02d}T00:00:00+00:00',cloud=float(cloud.mean()),clear=float(clear.mean())))
            (folder/'manifest.json').write_text(json.dumps(dict(area=split,split=split,bands=list(BANDS),dates=rows,crs='EPSG:32644',transform=[10,0,500000,0,-10,1900000])))
        ds=TemporalDataset(root,'train',32); assert len(ds)==3
        batch=next(iter(DataLoader(ds,batch_size=2)))
        model=TemporalCloudNet(8)
        pred=model(*(batch[k] for k in ('observed','cloud','sar','context','valid','delta')))
        assert pred.shape==batch['truth'].shape and torch.isfinite(pred).all()
        assert torch.equal(pred*(1-batch['cloud']),batch['truth']*(1-batch['cloud']))
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
        loaders={s:DataLoader(TemporalDataset(root,s,32),batch_size=2) for s in ('train','val','test')}
        print('train',run(model,loaders['train'],torch.device('cpu'),opt))
        for single in (False,True): print('test',single,run(model,loaders['test'],torch.device('cpu'),single=single))
        _,a,_=grid(78.25,17.75,256); assert a.a==10 and a.e==-10
        checkpoint=Path(root)/'fixture.pt'; dest=Path(root)/'fixture.tif'
        torch.save(dict(state=model.state_dict(),config=dict(width=8,bands=list(BANDS),patch=32,single_date=False)),checkpoint)
        with patch('sys.argv',['predict','--area-dir',str(Path(root)/'test'),'--checkpoint',str(checkpoint),'--target-index','1','--out',str(dest)]): predict()
        with rasterio.open(dest) as f:
            assert f.count==12 and f.crs.to_epsg()==32644 and np.isfinite(f.read()).all()
    print('PASS: offline synthetic fixture, temporal forward/backward, mask preservation, evaluation and single-date ablation')


if __name__=='__main__': main()
