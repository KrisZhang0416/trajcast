#!/usr/bin/env python3
"""Exactly one GPU allocation, four fresh differential-rate fine-tuning fits."""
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
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=43)
    p.add_argument('--epochs',type=int,default=1500);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    def status(stage,**details):
        value={'stage':stage,'updated_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**details}
        temporary=args.output/'status.tmp';temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(args.output/'status.json')
        print(json.dumps(value),flush=True)
    try:
        os.chdir(args.project);os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
        import torch
        import yaml
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        plan_path=args.project/'configs/quartz_low_lr_study.json';plan=json.loads(plan_path.read_text());root=Path(plan['root'])
        config=args.project/'configs/quartz_low_lr.yaml';options=yaml.safe_load(config.read_text())
        if args.epochs!=1500 or options['max_epochs']!=1500 or options['early_stopping_enabled']:
            raise ValueError('All cases require exactly1500epochs, without early stopping')
        if not options['differential_learning_rates'] or options['backbone_learning_rate']!=1e-4 or options['md_head_learning_rate']!=1e-3:
            raise ValueError('Incorrect differential learning rates')
        references=json.loads(Path(plan['reference']).read_text())
        if references['model_config']['num_hidden_channels']!=32 or references['model_config']['num_mp_layers']!=3:
            raise ValueError('Architecture changed')
        for seed in plan['seeds']:
            source=references['seeds'][str(seed)]
            if hashlib.sha256(Path(source['checkpoint']).read_bytes()).hexdigest()!=source['sha256']:
                raise ValueError('Source hash mismatch seed'+str(seed))
        status('cuda_ready',gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),seeds=plan['seeds'],
               backbone_lr=1e-4,md_head_lr=1e-3,epochs_per_case=1500,early_stopping=False,training_order=plan['training_order'])
        subprocess.run(['nvidia-smi'],check=True)
        common=[sys.executable,'-u','-m','trajcast.finetuning.train_paper','--plan',str(plan_path),'--config',str(config),
                '--mode','finetune','--device','cuda']
        for run in plan['training_order']:
            folder=root/'pilot'/f"seed{run['seed']}"/run['case']
            status('gpu_pilot',seed=run['seed'],case=run['case'])
            subprocess.run(common+['--seed',str(run['seed']),'--fraction',run['fraction'],'--output',str(folder),
                '--epochs','2','--max-train-batches','25','--max-validation-batches','8'],check=True)
            meta=json.loads((folder/'run_config.json').read_text());groups=meta['optimizer_parameter_groups']
            if [group['name'] for group in groups]!=['backbone','md_head'] or [group['initial_learning_rate'] for group in groups]!=[1e-4,1e-3]:
                raise ValueError('Pilot optimizer groups differ')
            if meta['initial_optimizer_state_count'] or meta['audit']['source_epoch']!=500:raise ValueError('Pilot initialization differs')
        (args.output/'pilot_passed.json').write_text(json.dumps({'cases':4,'source_epoch':500,'learning_rates':[1e-4,1e-3]},indent=2)+'\n')
        official=Path(plan['official_control']);manifest=json.loads((official/'download_manifest.json').read_text())
        for name,record in manifest['files'].items():
            if hashlib.sha256((official/Path(name).name).read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Official hash mismatch')
        assess=[sys.executable,'-u','-m','trajcast.finetuning.paper_assess','--plan',str(plan_path),'--config',str(config)]
        status('official_model_control')
        control=args.output/'official_control'
        subprocess.run(assess+['--checkpoint',str(official/'state_dict_e3nn.pt'),'--official-config',str(official/'config_e3nn.yaml'),
            '--output',str(control),'--replicas','1','--equilibration-steps','100','--production-steps','3334'],check=True)
        report=json.loads((control/'assessment_complete.json').read_text())
        if report['completed']!=1 or report['test_errors']['displacement_mae_A']>.005 or report['test_errors']['velocity_mae_A_per_fs']>.0005:
            raise ValueError('Official control failed; inspect evaluation implementation')
        for run in plan['training_order']:
            folder=root/f"seed{run['seed']}"/run['case'];status('training',seed=run['seed'],case=run['case'],epochs=1500)
            subprocess.run(common+['--seed',str(run['seed']),'--fraction',run['fraction'],'--output',str(folder)],check=True)
            result=json.loads((folder/'training_complete.json').read_text())
            if result['completed_epochs']!=1500 or result['stop_reason']!='max_epochs':raise ValueError('Incomplete epoch budget')
        for run in plan['training_order']:
            folder=root/f"seed{run['seed']}";status('assessment',seed=run['seed'],case=run['case'])
            subprocess.run(assess+['--checkpoint',str(folder/run['case']/'best.pt'),
                '--output',str(folder/f"assessment_{run['case']}")],check=True)
        status('succeeded',output=str(root),cases=4,epochs_per_case=1500)
    except BaseException as exc:
        status('failed',error=repr(exc));traceback.print_exc();raise


if __name__=='__main__':main()
