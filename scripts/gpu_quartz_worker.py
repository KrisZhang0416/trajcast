#!/usr/bin/env python3
"""One GPU per seed: matched pilots, four fresh training runs, then assessments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


CASES=[('ft_full','finetune','full'),('scratch_full','scratch','full'),
       ('ft_half','finetune','half'),('scratch_half','scratch','half')]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--epochs',type=int,default=20000,help='Compatibility argument: optimizer updates per case, NOT epochs')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    def status(stage,**kwargs):
        value={'stage':stage,'seed':args.seed,'updated_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs}
        temp=args.output/'status.tmp';temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(args.output/'status.json')
        print(json.dumps(value),flush=True)
    try:
        os.chdir(args.project)
        # Set before torch imports and pass into every training/evaluation process.
        os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
        import torch
        import yaml
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        plan=json.loads((args.project/'configs/quartz_study.json').read_text())
        cache=Path(plan['cache']);references=Path(plan['reference'])
        if not all((cache/f).exists() for f in ['manifest.json','rms_full.json','rms_half.json']):
            raise FileNotFoundError('Prepared quartz cache incomplete')
        registry=json.loads(references.read_text());source=registry['seeds'][str(args.seed)]
        if hashlib.sha256(Path(source['checkpoint']).read_bytes()).hexdigest()!=source['sha256']:
            raise ValueError('Epoch500 checkpoint hash differs')
        status('cuda_ready',gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),source=source,
               optimizer_steps_per_case=args.epochs,cases=[x[0] for x in CASES])
        subprocess.run(['nvidia-smi'],check=True)
        config=args.project/'configs/quartz_finetune.yaml'
        common=[sys.executable,'-u','-m','trajcast.finetuning.train','--cache',str(cache),
                '--references',str(references),'--config',str(config),'--seed',str(args.seed),'--device','cuda']
        for label,mode,fraction in CASES:
            status('pilot',case=label,updates=200)
            subprocess.run(common+['--mode',mode,'--fraction',fraction,'--output',str(args.output/'pilot'/label),
                                   '--steps','200','--validation-interval','100','--max-validation-batches','8'],check=True)
        def check_pair(root,fraction):
            ft=json.loads((root/f'ft_{fraction}'/'run_config.json').read_text())
            sc=json.loads((root/f'scratch_{fraction}'/'run_config.json').read_text())
            if ft['initial_optimizer_state_count'] or sc['initial_optimizer_state_count']:raise ValueError('Reused optimizer')
            for key in ['indices','rms_targets','options','half_indices_sha256']:
                if ft[key]!=sc[key]:raise ValueError('Unmatched comparison '+key)
            if ft['audit']['md_readout_initial_sha256']!=sc['audit']['md_readout_initial_sha256']:
                raise ValueError('Unmatched fresh MD readouts')
            if sc['audit']['source_checkpoint'] is not None or ft['audit']['source_epoch']!=500:
                raise ValueError('Wrong initialization')
            if (root/f'ft_{fraction}'/'first_batches.json').read_bytes()!=(root/f'scratch_{fraction}'/'first_batches.json').read_bytes():
                raise ValueError('Unmatched training example order')
        for fraction in ['full','half']:check_pair(args.output/'pilot',fraction)
        (args.output/'pilot_passed.json').write_text(json.dumps({'matched_pairs':True,'updates_per_case':200},indent=2)+'\n')
        for label,mode,fraction in CASES:
            status('training',case=label,optimizer_steps=args.epochs)
            subprocess.run(common+['--mode',mode,'--fraction',fraction,'--output',str(args.output/label),
                                   '--steps',str(args.epochs)],check=True)
        for fraction in ['full','half']:check_pair(args.output,fraction)
        # All validation selection is finished before any test set assessment.
        for label,_,_ in CASES:
            status('assessment',case=label)
            subprocess.run([sys.executable,'-u','-m','trajcast.finetuning.assess',
                            '--checkpoint',str(args.output/label/'best.pt'),'--cache',str(cache),
                            '--protocol',str(plan['protocol']),'--output',str(args.output/f'assessment_{label}')],check=True)
        results={label:json.loads((args.output/f'assessment_{label}'/'assessment_complete.json').read_text()) for label,_,_ in CASES}
        (args.output/'results.json').write_text(json.dumps(results,indent=2)+'\n')
        subprocess.run([sys.executable,str(args.project/'scripts/collect_quartz_results.py'),
                        '--root',str(args.output.parent)],check=True)
        status('succeeded',results=str(args.output/'results.json'))
    except BaseException as exc:
        status('failed',error=repr(exc));traceback.print_exc();raise


if __name__=='__main__':main()
