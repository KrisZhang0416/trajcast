#!/usr/bin/env python3
"""CUDA temporal pilot, immutable epoch-500 handoff, then 1000 new stage epochs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--resume',type=Path,required=True)
    p.add_argument('--resume-sha256')
    p.add_argument('--epochs',type=int,default=1000)
    p.add_argument('--save-epochs',type=int,nargs='+',default=[250,500,750,1000])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    def status(stage,**details):
        value={'stage':stage,'updated_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**details}
        tmp=a.output/'status.tmp';tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(a.output/'status.json')
        print(json.dumps(value),flush=True)
    try:
        status('initializing')
        import torch
        import yaml
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        os.chdir(a.project)
        status('cuda_ready',gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),times_fs=[0,5,10])
        subprocess.run(['nvidia-smi'],check=True)
        sources=json.loads((a.project/'configs/temporal_sources.json').read_text())[str(a.seed)]
        if str(a.resume)!=sources['initialize']:
            raise ValueError('Initialization path differs from the authorized source record')
        # Validate CUDA, optimizer migration, frozen warmup and joint update now,
        # even if the original job has not reached its first saved milestone.
        pilot_source=Path(sources['pilot_initialize'])
        pilot_hash=hashlib.sha256(pilot_source.read_bytes()).hexdigest()
        if pilot_hash!=sources['pilot_sha256']:raise ValueError('Pilot source hash mismatch')
        config=yaml.safe_load((a.project/'configs/pretrain_temporal.yaml').read_text())
        pilot=dict(config);pilot['normalization_structures']=8;pilot['num_workers']=2
        pilot_path=a.output/'pilot.yaml';pilot_path.write_text(yaml.safe_dump(pilot))
        status('gpu_pilot')
        subprocess.run([sys.executable,'-u','-m','trajcast.pretraining.train_temporal',
                        '--config',str(pilot_path),'--initialize',str(pilot_source),'--initialize-sha256',pilot_hash,
                        '--output',str(a.output/'pilot'),'--device','cuda','--epochs','3',
                        '--max-train-structures','8','--max-val-structures','4','--max-batches','2',
                        '--smoke','--save-epochs'],check=True)
        rows=[json.loads(line) for line in (a.output/'pilot/metrics.jsonl').read_text().splitlines()]
        if abs(rows[0]['val']['time_losses'][0]-rows[1]['val']['time_losses'][0])>1e-5:
            raise RuntimeError('Frozen current-time validation predictions drifted during warmup')
        (a.output/'pilot_passed.json').write_text(json.dumps({'epochs':len(rows),'freeze_verified':True,
                                                          'joint_update_verified':not rows[-1]['current_frozen']},indent=2)+'\n')
        status('waiting_for_epoch500',checkpoint=str(a.resume),source_job_id=sources['source_job_id'])
        deadline=time.monotonic()+72*3600
        while not a.resume.exists():
            if time.monotonic()>deadline:raise TimeoutError('Epoch-500 handoff unavailable after 72 hours')
            time.sleep(30)
        digest=hashlib.sha256(a.resume.read_bytes()).hexdigest()
        if a.resume_sha256 and digest!=a.resume_sha256:raise ValueError('Source hash changed after submission')
        source=torch.load(a.resume,map_location='cpu',weights_only=True)
        if source['next_epoch']!=500 or source['run_config']['training']['seed']!=a.seed:
            raise ValueError('Source epoch or seed mismatch')
        del source
        reference={'checkpoint':str(a.resume),'sha256':digest,'source_job_id':sources['source_job_id'],
                   'source_epoch':500,'seed':a.seed,'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        reference_path=a.output/'initialization_record.json'
        reference_path.write_text(json.dumps(reference,indent=2)+'\n')
        # Re-read the pinned record; the trainer independently hashes before loading.
        reference=json.loads(reference_path.read_text())
        config['epochs']=a.epochs;config['save_epochs']=a.save_epochs
        path=a.output/'pretrain.yaml';path.write_text(yaml.safe_dump(config))
        status('temporal_pretraining',source_epoch=500,new_stage_epochs=a.epochs,save_epochs=a.save_epochs,
               initialize_sha256=reference['sha256'])
        subprocess.run([sys.executable,'-u','-m','trajcast.pretraining.train_temporal',
                        '--config',str(path),'--initialize',str(a.resume),'--initialize-sha256',reference['sha256'],
                        '--output',str(a.output/'pretraining'),'--device','cuda'],check=True)
        status('succeeded',checkpoint=str(a.output/f'pretraining/epoch{a.epochs:04d}.pt'))
    except BaseException as exc:
        status('failed',error=repr(exc));traceback.print_exc();raise


if __name__=='__main__':main()
