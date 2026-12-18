#!/usr/bin/env python3
"""Three-time training from random weights; no reference checkpoint or handoff."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--epochs',type=int,default=1000)
    parser.add_argument('--save-epochs',type=int,nargs='+',default=[250,500,750,1000])
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    def status(stage,**details):
        value={'stage':stage,'updated_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
               'initialization_mode':'random','seed':args.seed,**details}
        temp=args.output/'status.tmp';temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(args.output/'status.json')
        print(json.dumps(value),flush=True)
    try:
        status('initializing')
        import torch
        import yaml
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        os.chdir(args.project)
        status('cuda_ready',gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__))
        subprocess.run(['nvidia-smi'],check=True)
        config=yaml.safe_load((args.project/'configs/pretrain_temporal_scratch.yaml').read_text())
        config['base_config']=str(args.project/'configs/pretrain_mp20.yaml')
        pilot=dict(config);pilot['normalization_structures']=8;pilot['num_workers']=2
        pilot_path=args.output/'pilot.yaml';pilot_path.write_text(yaml.safe_dump(pilot))
        command=[sys.executable,'-u','-m','trajcast.pretraining.train_temporal','--from-scratch',
                 '--seed',str(args.seed),'--device','cuda']
        status('gpu_pilot_random_init')
        subprocess.run(command+['--config',str(pilot_path),'--output',str(args.output/'pilot'),
                               '--epochs','3','--max-train-structures','8','--max-val-structures','4',
                               '--max-batches','2','--save-epochs'],check=True)
        record=json.loads((args.output/'pilot/run_config.json').read_text())
        if record['initialize'] is not None or record['source_epoch']!=0 or record['initial_optimizer_state_count']!=0:
            raise ValueError('Pilot did not start from fresh random weights/optimizer')
        rows=[json.loads(x) for x in (args.output/'pilot/metrics.jsonl').read_text().splitlines()]
        if any(x['current_frozen'] for x in rows):raise ValueError('Random backbone was frozen')
        (args.output/'pilot_passed.json').write_text(json.dumps({'epochs':len(rows),'random_init_verified':True,
                                                               'all_times_joint_from_epoch1':True},indent=2)+'\n')
        config['epochs']=args.epochs;config['save_epochs']=args.save_epochs
        path=args.output/'pretrain.yaml';path.write_text(yaml.safe_dump(config))
        status('temporal_pretraining',epochs=args.epochs,save_epochs=args.save_epochs,times_fs=config['times_fs'])
        # This launches a fresh process and reinitializes the model. Pilot weights are never loaded.
        subprocess.run(command+['--config',str(path),'--output',str(args.output/'pretraining')],check=True)
        status('succeeded',checkpoint=str(args.output/f'pretraining/epoch{args.epochs:04d}.pt'))
    except BaseException as exc:
        status('failed',error=repr(exc));traceback.print_exc();raise


if __name__=='__main__':main()
