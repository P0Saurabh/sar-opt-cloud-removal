"""Offline regression test for snapshot, training-only, resume and test gates."""
import json
import io
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import freeze, train, overnight
from .collect import BANDS
from .baselines import DSen2CRLite,GLFCRLite,UnCRtainTSLite
from torch.utils.data import DataLoader


def invoke(fn, argv):
    with patch('sys.argv',['fixture',*argv]): fn()


def main():
    torch.set_num_threads(2)
    rng=np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp); source=root/'source'; snapshot=root/'snapshot'; out=root/'model'
        for area,split in [('telangana_fields','train'),('bihar_fields','val'),
                           ('karnataka_fields','test'),('west_bengal_fields','test')]:
            folder=source/area; folder.mkdir(parents=True); rows=[]
            for i in range(4):
                cloud=np.zeros((32,32),bool)
                if i==1: cloud[:16]=True
                np.savez(folder/f'{i}.npz',optical=rng.uniform(.1,.8,(12,32,32)).astype(np.float32),
                         sar=rng.random((2,32,32),dtype=np.float32),clear=~cloud,cloud=cloud,sar_valid=np.ones_like(cloud))
                rows.append(dict(file=f'{i}.npz',date=f'2025-07-{i*5+1:02d}T00:00:00+00:00',
                                 cloud=float(cloud.mean()),clear=float((~cloud).mean())))
            (folder/'manifest.json').write_text(json.dumps(dict(area=area,split=split,bands=list(BANDS),
                settings=['fixture',32],dates=rows)),encoding='utf-8')
        invoke(freeze.main,['--source',str(source),'--out',str(snapshot),'--patch','32','--train-stride','16'])
        lock=freeze.verify(snapshot)
        assert lock['counts']=={'train':3,'val':3,'test':6}
        assert not lock['one_test_aoi_pilot']
        assert lock['cloud_coverage_counts']['test']['40-60%']==6
        batch=next(iter(DataLoader(train.TemporalDataset(snapshot,'train',patch=32),batch_size=2)))
        for model in (DSen2CRLite(width=32),GLFCRLite(width=32),UnCRtainTSLite(width=32)):
            pred=model(*(batch[k] for k in ('observed','cloud','sar','context','valid','delta')))
            assert pred.shape==batch['truth'].shape and torch.isfinite(pred).all()
            assert torch.equal(pred*(1-batch['cloud']),batch['truth']*(1-batch['cloud']))
            train.loss_fn(pred,batch['truth'],batch['cloud']*batch['target_valid']).backward()
            assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        with redirect_stdout(io.StringIO()) as captured:
            invoke(overnight.main,['--data',str(snapshot),'--out',str(root/'queue'),
                                   '--run-id','fixture','--dry-run'])
        assert 'glf_cr_lite' in captured.getvalue() and '--train-only' in captured.getvalue()
        common=['--data',str(snapshot),'--out',str(out),'--model','temporal_v4','--width','8','--patch','32',
                '--train-stride','16','--epochs','2','--batch-size','2','--workers','0','--context-erode','2',
                '--scheduler','cosine','--augment','--without-sar']
        original=train.atomic_checkpoint
        def interrupt_after_first(path,value):
            original(path,value)
            if path.name=='last.pt' and value['epoch']==1:
                raise RuntimeError('intentional interruption after durable checkpoint')
        try:
            with patch.object(train,'atomic_checkpoint',interrupt_after_first):
                invoke(train.main,common+['--train-only'])
        except RuntimeError as exc:
            assert 'intentional interruption' in str(exc)
        assert (out/'last.pt').exists() and not (out/'test.json').exists()
        invoke(train.main,common+['--train-only','--resume'])
        assert not (out/'test.json').exists()
        summary=json.loads((out/'validation_summary.json').read_text())
        assert summary['epochs_completed']==2
        invoke(train.main,common+['--eval-only'])
        result=json.loads((out/'test.json').read_text())
        assert result['sample_sha256']==lock['sample_sha256']
        assert sum(v['n'] for v in result['cloud_bins'].values())==6
        assert result['clear_valid_MAE']==0
        assert result['cloud_interior_SSIM_n']==6
        assert (out/'cloud_40_60.png').exists() and (out/'nearest_40_60.png').exists()
        # A modified frame cannot pass verification.
        frame=snapshot/'telangana_fields'/'0.npz'
        with frame.open('ab') as fh: fh.write(b'changed')
        try: freeze.verify(snapshot)
        except ValueError: pass
        else: raise AssertionError('Modified snapshot was accepted')
        print('PASS: frozen data, checkpoint interruption/resume, validation-only selection, evaluation, cloud bins, visual output, corruption rejection')


if __name__=='__main__':
    main()
