"""Sequential, resumable GPU experiments; select on validation before test evaluation."""
import argparse
import csv
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .freeze import verify
from .train import atomic_json
from .upload_hf import sha256_file


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path,help='Frozen temporal dataset')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--repo',default='saurabh04/pgcp-ai-cloud-removal-results')
    p.add_argument('--run-id',required=True)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--extended-epochs',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--max-hours',type=float,default=12,help='Soft planning window; complete active run and final evaluation')
    p.add_argument('--hard-hours',type=float,help='Hard GPU deadline (default soft limit + 2h)')
    p.add_argument('--checkpoint-minutes',type=float,default=30)
    p.add_argument('--single-date-root',type=Path,help='Existing project containing SEN12MS-CR; optional')
    p.add_argument('--single-date-manifest',type=Path,help='Original V5 split_manifest.json; required with single-date-root')
    p.add_argument('--no-upload',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if not args.run_id or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-' for c in args.run_id):
        p.error('run-id must be a simple identifier')
    if args.epochs<1 or args.extended_epochs<args.epochs or args.max_hours<=0 or args.checkpoint_minutes<=0 or args.batch_size<1:
        p.error('Invalid training budget')
    hard_hours=args.hard_hours if args.hard_hours is not None else args.max_hours+2
    if hard_hours<args.max_hours: p.error('Hard deadline must be at least the soft window')
    if bool(args.single_date_root)!=bool(args.single_date_manifest):
        p.error('Provide both single-date options or neither')
    if args.single_date_manifest and not args.single_date_manifest.is_file():
        print('Original single-date manifest missing: temporal queue will proceed; single-date ablation skipped.',flush=True)
        args.single_date_root=args.single_date_manifest=None
    args.data=args.data.resolve()
    args.out=args.out.resolve()
    lock=verify(args.data)
    protocol=lock['protocol']
    starts=time.monotonic()
    deadline=starts+args.max_hours*3600
    hard_deadline=starts+hard_hours*3600
    common=[sys.executable,'-u','-m','p5000_benchmark.temporal.train',
            '--data',str(args.data),'--patch',str(protocol['patch']),
            '--train-stride',str(protocol['train_stride']),'--max-gap',str(protocol['max_gap']),
            '--contexts',str(protocol['contexts']),'--min-target-valid',str(protocol['min_target_valid']),
            '--batch-size',str(args.batch_size),'--workers',str(args.workers),'--max-vram-gb','12',
            '--scheduler','cosine','--lr','0.0003','--dropout','0.05',
            '--context-erode','2','--augment','--require-cuda','--seed','42']
    def spec(name,model,width,epochs=None,extra=(),edge=.2):
        return dict(name=name,model=model,width=width,epochs=epochs or args.epochs,extra=list(extra),edge=edge)
    primary=[spec('v4_w32','temporal_v4',32),spec('uncrtaints_lite','uncrtaints_lite',32),
             spec('glf_cr_lite','glf_cr_lite',32),spec('dsen2_cr_lite','dsen2_cr_lite',32),
             spec('v4_w48','temporal_v4',48)]
    def cmd(s,mode,nearest=False,resume=False):
        return common+['--out',str(args.out/s['name']),'--model',s['model'],'--width',str(s['width']),
                       '--epochs',str(s['epochs']),'--edge-weight',str(s['edge'])]+s['extra']+[mode]+(
                       ['--skip-nearest'] if mode=='--eval-only' and not nearest else [])+(['--resume'] if resume else [])
    if args.dry_run:
        print(json.dumps({'primary':[cmd(s,'--train-only') for s in primary],
                          'next':'Validation-selected width; no-SAR/no-temporal/no-edge ablations; optional 40-epoch fresh run; final test; optional matched SEN12MS-CR V4.',
                          'one_test_aoi_pilot':lock['one_test_aoi_pilot']},indent=2))
        return

    # An additional process-level lock prevents duplicate queue instances on Linux.
    import fcntl
    import torch
    args.out.mkdir(parents=True,exist_ok=True)
    guard=(args.out/'.queue.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not torch.cuda.is_available(): raise RuntimeError('No CUDA: refusing overnight CPU fallback')
    free,total=torch.cuda.mem_get_info()
    print(f'CUDA {torch.cuda.get_device_name(0)} | free {free/1024**3:.2f}/{total/1024**3:.2f} GiB',flush=True)
    if free<12*1024**3: raise RuntimeError('Less than 12 GiB CUDA memory free; avoid a shared GPU collision')
    if shutil.disk_usage(args.out).free<5*1024**3: raise RuntimeError('Less than 5 GiB free output space')
    meta=args.out/'queue_status'; meta.mkdir(exist_ok=True)
    plan={
        'run_id':args.run_id,'dataset_lock_sha256':sha256_file(args.data/'dataset_lock.json'),
        'protocol':protocol,'primary':primary,'extended_epochs':args.extended_epochs,
        'batch_size':args.batch_size,'workers':args.workers,'one_test_aoi_pilot':lock['one_test_aoi_pilot'],
        'soft_hours':args.max_hours,'hard_hours':hard_hours,
        'code_sha256':{name:sha256_file(Path(__file__).parent/name) for name in
                       ('train.py','baselines.py','predict.py','freeze.py','overnight.py','upload_hf.py','collect.py','validate.py','../metrics.py')},
        'single_date_manifest_sha256':sha256_file(args.single_date_manifest) if args.single_date_manifest else None,
    }
    plan_path=meta/'queue_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text(encoding='utf-8'))!=plan:
        raise RuntimeError('Queue configuration or source changed. Use a fresh run ID/output folder.')
    atomic_json(plan_path,plan)
    shutil.copy2(args.data/'dataset_lock.json',meta/'dataset_lock.json')
    status_path=meta/'status.json'
    status=json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {'run_id':args.run_id,'runs':{}}
    def save():
        status['updated']=stamp()
        atomic_json(status_path,status)
    def state(name,**changes):
        status['runs'].setdefault(name,{}).update(changes)
        save()
        print(name,changes,flush=True)
    def upload(folder,name,partial=False):
        if args.no_upload: return True
        command=[sys.executable,'-u','-m','p5000_benchmark.temporal.upload_hf',
                 '--run-dir',str(folder),'--run-name',f'{args.run_id}/{name}','--repo',args.repo]
        if partial: command+=['--include-last']
        for _ in range(2 if not partial and name!='queue_status' else 1):
            try:
                if subprocess.run(command,timeout=60 if name=='queue_status' else 180,check=False).returncode==0: return True
            except subprocess.TimeoutExpired: print('Upload timed out; local results retained',flush=True)
        return False
    if not args.no_upload:
        try:
            from huggingface_hub import HfApi
            from .upload_hf import load_hf_token
            api=HfApi(token=load_hf_token())
            info=api.repo_info(args.repo)
            print(f'Hugging Face repository verified; private={info.private}',flush=True)
        except Exception as e:
            print(f'Hugging Face preflight failed ({type(e).__name__}); training remains local and uploads will be retried.',flush=True)
    status['phase']='training'
    save()
    upload(meta,'queue_status')

    def launch(name,command,folder,cwd=None):
        folder.mkdir(parents=True,exist_ok=True)
        if time.monotonic()>=hard_deadline:
            state(name,active=False,returncode=124)
            return 124
        with (folder/'run.log').open('a',encoding='utf-8') as log:
            log.write(f'\n{stamp()} {command}\n'); log.flush()
            child=subprocess.Popen(command,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state(name,active=True,pid=child.pid)
            while True:
                try:
                    rc=child.wait(timeout=max(.1,min(args.checkpoint_minutes*60,hard_deadline-time.monotonic())))
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic()>=hard_deadline:
                        # Stop only the process group created by this queue; completed
                        # atomic epoch checkpoints remain available for a manual resume.
                        try: os.killpg(child.pid,signal.SIGTERM)
                        except ProcessLookupError: pass
                        try: child.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            try: os.killpg(child.pid,signal.SIGKILL)
                            except ProcessLookupError: pass
                            child.wait()
                        rc=124
                        break
                    if (folder/'last.pt').exists() and time.monotonic()+240<hard_deadline:
                        upload(folder,f'{name}/progress',partial=True)
                    save()
                    if time.monotonic()+60<hard_deadline: upload(meta,'queue_status')
        state(name,active=False,returncode=rc)
        return rc

    successful=[]
    def train(s,optional=False):
        name=s['name']; folder=args.out/name
        summary=folder/'validation_summary.json'
        if summary.exists() and json.loads(summary.read_text())['epochs_completed']==s['epochs']:
            state(name,train='complete')
            successful.append(s)
            return True
        if optional and time.monotonic()>deadline-900:
            state(name,train='skipped_time_budget'); return False
        rc=1
        for attempt in range(2):
            resume=(folder/'last.pt').exists()
            if (folder/'best.pt').exists() and not resume: break
            state(name,train='running',attempt=attempt+1,resumed=resume)
            rc=launch(name,cmd(s,'--train-only',resume=resume),folder)
            if rc==0 and summary.exists(): break
            if rc==124: break
        ok=rc==0 and summary.exists()
        state(name,train='complete' if ok else 'failed')
        state(name,upload='ok' if upload(folder,name,partial=not ok) else 'pending')
        if ok: successful.append(s)
        return ok

    for s in primary: train(s)
    def score(s):
        return json.loads((args.out/s['name']/'validation_summary.json').read_text())['best_val_cloud_PSNR']
    candidates=[s for s in successful if s['name'] in ('v4_w32','v4_w48')]
    if not candidates:
        status['phase']='failed_no_v4'; save(); upload(meta,'queue_status'); raise RuntimeError('No V4 experiment completed')
    selected=max(candidates,key=score)
    w=selected['width']
    selection={'matched_budget_winner':selected['name'],'validation_cloud_PSNR':score(selected),
               'candidates':{s['name']:score(s) for s in candidates},'rule':'highest validation cloud-only PSNR; never use test metrics'}
    atomic_json(meta/'selection.json',selection)
    for s in (spec(f'v4_w{w}_no_sar','temporal_v4',w,extra=['--without-sar']),
              spec(f'v4_w{w}_no_temporal','temporal_v4',w,extra=['--single-date']),
              spec(f'v4_w{w}_no_edge','temporal_v4',w,edge=0)):
        train(s,optional=True)
    history=json.loads((args.out/selected['name']/'history.json').read_text())
    estimated_extended=sum(r['seconds'] for r in history)/len(history)*args.extended_epochs*1.3
    extended=spec(f'v4_w{w}_extended','temporal_v4',w,args.extended_epochs)
    if args.extended_epochs>args.epochs and (args.out/extended['name']/'validation_summary.json').exists():
        train(extended)
    elif args.extended_epochs>args.epochs and time.monotonic()+estimated_extended+900<deadline:
        train(extended,optional=True)
    else: state(extended['name'],train='skipped_time_budget_or_equal_epochs')
    final_candidates=[s for s in successful if s['name'] in (selected['name'],extended['name'])]
    final=max(final_candidates,key=score)
    selection.update(final_winner=final['name'],final_validation_cloud_PSNR=score(final),
                     extended_run_budget_differs=True)
    atomic_json(meta/'selection.json',selection)
    status['phase']='evaluation'; save(); upload(meta,'queue_status')
    # Only now expose test scores. Evaluate winner first; nearest-clear uses identical context protocol.
    ordered=[final]+[s for s in successful if s!=final]
    rows=[]
    for s in ordered:
        name=s['name']; folder=args.out/name
        if not (folder/'test.json').exists():
            rc=launch(name,cmd(s,'--eval-only',nearest=s==final),folder)
        else: rc=0
        ok=rc==0 and (folder/'test.json').exists()
        state(name,test='complete' if ok else 'failed')
        if ok:
            metric=json.loads((folder/'test.json').read_text())
            if metric['sample_sha256']!=lock['sample_sha256']: raise RuntimeError(f'Test split mismatch in {name}')
            rows.append({'name':name,'epochs':s['epochs'],'val_cloud_PSNR':score(s),
                         **{k:metric[k] for k in ('cloud_PSNR','cloud_MAE','cloud_SAM','cloud_NDVI_Err','cloud_interior_SSIM','SSIM','clear_valid_MAE','infer_ms','peak_vram_gb','parameters','train_peak_vram_gb','training_seconds')},
                         'cloud_bins':metric['cloud_bins'],'per_aoi':metric['per_aoi']})
            if 'nearest_clear_baseline' in metric:
                rows.append({'name':'nearest_clear','epochs':0,**metric['nearest_clear_baseline']})
            atomic_json(meta/'comparison.json',rows)
            columns=['name','epochs','val_cloud_PSNR','cloud_PSNR','cloud_MAE','cloud_SAM','cloud_NDVI_Err',
                     'cloud_interior_SSIM','SSIM','clear_valid_MAE','parameters','infer_ms','peak_vram_gb',
                     'train_peak_vram_gb','training_seconds']
            tmp=meta/'comparison.csv.tmp'
            with tmp.open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
                writer.writeheader(); writer.writerows(rows)
            os.replace(tmp,meta/'comparison.csv')
        state(name,upload='ok' if upload(folder,name) else 'pending')
    if args.single_date_root:
        name='single_date_cloud_gated_v4'
        folder=args.out/name
        if time.monotonic()+3.5*3600<deadline:
            folder.mkdir(exist_ok=True)
            target=folder/'split_manifest.json'
            if not target.exists(): shutil.copy2(args.single_date_manifest,target)
            if sha256_file(target)!=plan['single_date_manifest_sha256']:
                raise RuntimeError('Original single-date manifest differs')
            command=[sys.executable,'-u','p5000_benchmark/run_benchmark.py','--data-dir','.',
                     '--max-scenes','41','--max-patches','6000','--crop-size','256','--epochs','20',
                     '--batch-size','4','--base-ch','48','--lr','0.0003','--seed','42','--workers','6',
                     '--max-vram-gb','14','--augment','--edge-weight','0.15',
                     '--models','cloud_gated_v4','--out-dir',str(folder)]
            # The existing benchmark checks the copied original split manifest against its generated split.
            rc=launch(name,command,folder,cwd=args.single_date_root.resolve())
            state(name,train='complete' if rc==0 else 'failed',upload='ok' if upload(folder,name) else 'pending')
        else: state(name,train='skipped_time_budget')
    # Retry any failed final uploads without discarding local files.
    for name,result in list(status['runs'].items()):
        if result.get('upload')=='pending' and (args.out/name).is_dir():
            state(name,upload='ok' if upload(args.out/name,name) else 'pending')
    status['phase']='complete' if all(r.get('test')!='failed' and r.get('train')!='failed' for r in status['runs'].values()) else 'complete_with_failures'
    save()
    upload(meta,'queue_status')
    print(f'QUEUE FINISHED: {status["phase"]}; results: {args.out}',flush=True)


if __name__=='__main__':
    main()
