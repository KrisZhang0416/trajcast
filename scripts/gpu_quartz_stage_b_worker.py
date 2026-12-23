#!/usr/bin/env python3
"""First executable design block: X100/tau0, full+half quartz, resumable epochs."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=[42,43],required=True)
    p.add_argument('--mode',choices=['scratch','finetune'],required=True)
    p.add_argument('--epochs',type=int,default=1000)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    def status(stage,**extra):
        write(args.output/'status.json',{'stage':stage,'updated_at':dt.datetime.now(dt.timezone.utc).isoformat(),
             'seed':args.seed,'mode':args.mode,'x_percent':100 if args.mode=='finetune' else 0,
             'tau':0 if args.mode=='finetune' else None,'batch_size':32,**extra})
    try:
        import torch
        import yaml
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        spec=json.loads((args.source/'configs/stage_b_plan.json').read_text())
        # Verify frozen implementation/configs before beginning long training.
        manifest=json.loads(Path(spec.get('source_hashes',str(Path(spec['root'])/'source_hashes.json'))).read_text())
        for name,digest in manifest.items():
            if hashlib.sha256((args.source/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('Frozen source changed: '+name)
        config=args.source/f'configs/stage_b_{args.mode}.yaml';options=yaml.safe_load(config.read_text())
        if options['batch_size']!=32 or options['max_epochs']!=args.epochs or options['early_stopping_enabled']:
            raise ValueError('Unexpected batch/epoch/stopping settings')
        references=json.loads(Path(spec['reference']).read_text())
        checkpoint=references['seeds'][str(args.seed)]
        if hashlib.sha256(Path(checkpoint['checkpoint']).read_bytes()).hexdigest()!=checkpoint['sha256']:
            raise ValueError('epoch500 source hash mismatch')
        status('cuda_ready',gpu=torch.cuda.get_device_name(0),precision=64,epochs=args.epochs)
        train=[sys.executable,'-u','-m','trajcast.finetuning.train_paper','--plan',str(args.source/'configs/stage_b_plan.json'),
               '--config',str(config),'--seed',str(args.seed),'--mode',args.mode,'--device','cuda']
        # New processes prevent pilot weights/Adam state leaking into real runs.
        if not (args.output/'full/latest.pt').exists():
            status('gpu_pilot',fraction='full')
            subprocess.run(train+['--fraction','full','--output',str(args.output/'pilot'),
                                 '--epochs','1','--max-train-batches','8','--max-validation-batches','4'],
                           cwd=args.source,check=True)
        for fraction in ('full','half'):
            folder=args.output/fraction;complete=folder/'training_complete.json'
            if complete.exists():
                result=json.loads(complete.read_text())
                if result['completed_epochs']==args.epochs:continue
                raise RuntimeError('Existing incomplete run needs explicit resume review')
            resume=folder/'latest.pt'
            extra=['--resume',str(resume)] if resume.exists() else []
            status('training',fraction=fraction,epochs=args.epochs,resuming=bool(extra))
            subprocess.run(train+['--fraction',fraction,'--output',str(folder),*extra],cwd=args.source,check=True)
            result=json.loads(complete.read_text())
            if result['completed_epochs']!=args.epochs or result['stop_reason']!='max_epochs':
                raise ValueError('Training did not finish the requested epoch limit')
        for fraction in ('full','half'):
            status('assessment_100ps',fraction=fraction,replicas=3)
            subprocess.run([sys.executable,'-u','-m','trajcast.finetuning.paper_assess',
                '--plan',str(args.source/'configs/stage_b_plan.json'),'--config',str(config),
                '--checkpoint',str(args.output/fraction/'best.pt'),
                '--output',str(args.output/f'assessment_{fraction}_100ps'),'--replicas','3',
                '--equilibration-steps','100','--production-steps','3334'],cwd=args.source,check=True)
        status('completed_training_and_100ps_assessment',long_md_assessment='pending core-condition selection')
    except BaseException as exc:
        status('failed',error=repr(exc));raise


if __name__=='__main__':main()
