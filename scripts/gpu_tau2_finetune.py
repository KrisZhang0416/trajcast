#!/usr/bin/env python3
"""One seed42 quartz transfer from the pinned tau2 epoch1000 backbone."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys

PROJECT=Path(__file__).resolve().parents[1]


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True);p.add_argument('--slot',type=int,required=True)
    args=p.parse_args();study=json.loads(args.study.read_text());job=next(j for j in study['jobs'] if j['slot']==args.slot)
    root=Path(study['root']);output=Path(job['output']);output.mkdir(parents=True,exist_ok=True)
    def status(stage,**extra):save(output/'status.json',{'stage':stage,'slot':args.slot,'seed':42,'tau':2,'source_epoch':1000,
               'fraction':job['fraction'],'learning_rate_protocol':job['learning_rate_protocol'],
               'updated_at':dt.datetime.now(dt.timezone.utc).isoformat(),**extra})
    try:
        import torch
        import yaml
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        adoption=json.loads(Path(study['tau0_adopted_batch']).read_text());batch=adoption['batch_size']
        prop=torch.cuda.get_device_properties(0)
        performance=[json.loads((Path(study['tau0_root'])/f'calibration/slot{i}/report.json').read_text()) for i in range(1,5)]
        required=max(next(c['peak_gpu_bytes'] for c in r['candidates'] if c['batch_size']==batch) for r in performance)
        if required>prop.total_memory*.9:raise RuntimeError('Allocated GPU lacks the memory headroom required by the shared measured batch')
        references=json.loads((root/'references_tau2.json').read_text());ref=references['seeds']['42']
        if ref['epoch']!=1000 or ref['tau']!=2 or hashlib.sha256(Path(ref['checkpoint']).read_bytes()).hexdigest()!=ref['sha256']:
            raise ValueError('Production tau2epoch1000 checkpoint identity mismatch')
        config_name='formal_finetune.yaml' if job['learning_rate_protocol']=='low_lr' else 'formal_scratch.yaml'
        options=yaml.safe_load((Path(study['tau0_root'])/'configs'/config_name).read_text())
        options.update(max_epochs=1000,batch_size=batch,validation_batch_size=batch,num_workers=2)
        config=root/f'configs/slot{args.slot}.yaml';config.parent.mkdir(exist_ok=True);config.write_text(yaml.safe_dump(options,sort_keys=False))
        plan=root/'configs/plan.json'
        common=[sys.executable,'-u','-m','trajcast.finetuning.train_paper','--plan',str(plan),
                '--config',str(config),'--mode','finetune','--seed','42','--fraction',job['fraction'],'--device','cuda']
        status('gpu_pilot',gpu=prop.name,batch_size=batch)
        with (output/'pilot.log').open('w') as stream:
            subprocess.run(common+['--output',str(output/'pilot'),'--epochs','2','--max-train-batches','8','--max-validation-batches','4'],
                           cwd=PROJECT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        pilot=json.loads((output/'pilot/run_config.json').read_text())
        if pilot['audit']['source_epoch']!=1000 or pilot['audit']['source_tau']!=2:raise ValueError('Pilot transferred the wrong source')
        control=root/f'controls/slot{args.slot}.json';save(control,{'max_epochs':1000,'pause_after_epoch':False})
        status('training',gpu=prop.name,batch_size=batch,epochs=1000,control_file=str(control))
        with (output/'training.log').open('w') as stream:
            subprocess.run(common+['--output',str(output/'training'),'--control-file',str(control)],cwd=PROJECT,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
        done=json.loads((output/'training/training_complete.json').read_text())
        if done['stop_reason']=='user_requested_pause':status('paused_at_epoch_boundary',epoch=done['completed_epochs']);return
        if done['completed_epochs']!=json.loads(control.read_text())['max_epochs']:raise ValueError('Training epoch budget incomplete')
        status('assessment_100ps',batch_size=batch)
        with (output/'assessment.log').open('w') as stream:
            subprocess.run([sys.executable,'-u','-m','trajcast.finetuning.paper_assess','--plan',str(plan),'--config',str(config),
                '--checkpoint',str(output/'training/best.pt'),'--output',str(output/'assessment_100ps'),
                '--replicas','3','--equilibration-steps','100','--production-steps','3334'],cwd=PROJECT,
                stdout=stream,stderr=subprocess.STDOUT,check=True)
        status('completed_training_and_100ps_assessment',batch_size=batch)
    except BaseException as exc:status('failed',error=repr(exc));raise


if __name__=='__main__':main()
