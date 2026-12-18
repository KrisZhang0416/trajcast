#!/usr/bin/env python3
"""One seed, four fresh 1500-epoch fits, followed by paper-length assessments."""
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
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--epochs',type=int,default=1500);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    def status(stage,**details):
        value={'stage':stage,'seed':args.seed,'updated_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**details}
        path=args.output/'status.tmp';path.write_text(json.dumps(value,indent=2)+'\n');path.replace(args.output/'status.json')
        print(json.dumps(value),flush=True)
    try:
        os.chdir(args.project);os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
        import torch
        import yaml
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        if args.epochs!=1500:raise ValueError('User requires exactly1500epochs')
        plan_path=args.project/'configs/quartz_paper_study.json';plan=json.loads(plan_path.read_text())
        config=args.project/'configs/quartz_paper.yaml';options=yaml.safe_load(config.read_text())
        if options['early_stopping_enabled'] or options['max_epochs']!=1500:
            raise ValueError('User requires1500epochs without early stopping')
        reference=json.loads(Path(plan['reference']).read_text())['seeds'][str(args.seed)]
        if hashlib.sha256(Path(reference['checkpoint']).read_bytes()).hexdigest()!=reference['sha256']:
            raise ValueError('Source epoch500 hash mismatch')
        status('cuda_ready',gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
               epochs_per_case=1500,early_stopping=False,precision=64,source=reference,cases=[x[0] for x in CASES])
        subprocess.run(['nvidia-smi'],check=True)
        common=[sys.executable,'-u','-m','trajcast.finetuning.train_paper','--plan',str(plan_path),
                '--config',str(config),'--seed',str(args.seed),'--device','cuda']
        for label,mode,fraction in CASES:
            status('gpu_pilot',case=label)
            subprocess.run(common+['--mode',mode,'--fraction',fraction,'--output',str(args.output/'pilot'/label),
                '--epochs','2','--max-train-batches','25','--max-validation-batches','8'],check=True)
        def check_pairs(root):
            for fraction in ['full','half']:
                ft_path=root/f'ft_{fraction}';sc_path=root/f'scratch_{fraction}'
                ft=json.loads((ft_path/'run_config.json').read_text());sc=json.loads((sc_path/'run_config.json').read_text())
                for key in ['indices','rms_targets','options','half_indices_sha256']:
                    if ft[key]!=sc[key]:raise ValueError('Unmatched pair '+key)
                if ft['initial_optimizer_state_count'] or sc['initial_optimizer_state_count']:raise ValueError('Old optimizer reused')
                if ft['audit']['md_readout_initial_sha256']!=sc['audit']['md_readout_initial_sha256']:raise ValueError('Unmatched heads')
                if (ft_path/'first_batches.json').read_bytes()!=(sc_path/'first_batches.json').read_bytes():raise ValueError('Unmatched data order')
                if ft['audit']['source_epoch']!=500 or sc['audit']['source_checkpoint'] is not None:raise ValueError('Wrong source')
        check_pairs(args.output/'pilot')
        (args.output/'pilot_passed.json').write_text(json.dumps({'paired_cases':True,'steps_per_case':50,'precision':64})+'\n')
        # Independent official released-model check catches mapping, target-scale
        # and rollout implementation faults before any long training allocation.
        official=Path(plan['official_control']);control=args.output/'official_control'
        official_manifest=json.loads((official/'download_manifest.json').read_text())
        for filename,record in official_manifest['files'].items():
            if hashlib.sha256((official/Path(filename).name).read_bytes()).hexdigest()!=record['sha256']:
                raise ValueError('Official control hash mismatch '+filename)
        assessment=[sys.executable,'-u','-m','trajcast.finetuning.paper_assess','--plan',str(plan_path),'--config',str(config)]
        status('official_model_control')
        subprocess.run(assessment+['--checkpoint',str(official/'state_dict_e3nn.pt'),
            '--official-config',str(official/'config_e3nn.yaml'),'--output',str(control),
            '--replicas','1','--equilibration-steps','100','--production-steps','3334'],check=True)
        control_summary=json.loads((control/'assessment_complete.json').read_text());test=control_summary['test_errors']
        if test['displacement_mae_A']>.005 or test['velocity_mae_A_per_fs']>.0005:
            raise ValueError('Official control has unexpected one-step errors; inspect normalization/mapping')
        if control_summary['completed']!=1:raise ValueError('Official control100ps rollout failed; inspect pipeline')
        for label,mode,fraction in CASES:
            status('training',case=label,epochs=1500,early_stopping=False)
            subprocess.run(common+['--mode',mode,'--fraction',fraction,'--output',str(args.output/label)],check=True)
            complete=json.loads((args.output/label/'training_complete.json').read_text())
            if complete['completed_epochs']!=1500 or complete['stop_reason']!='max_epochs':raise ValueError('Did not complete1500epochs')
        check_pairs(args.output)
        for label,_,_ in CASES:
            status('paper_assessment',case=label,production_steps=500000,equilibration_steps=50000,replicas=3)
            subprocess.run(assessment+['--checkpoint',str(args.output/label/'best.pt'),
                                      '--output',str(args.output/f'assessment_{label}')],check=True)
        subprocess.run([sys.executable,str(args.project/'scripts/collect_quartz_paper_results.py'),
                        '--root',str(args.output.parent)],check=True)
        status('succeeded',epochs_per_case=1500,output=str(args.output))
    except BaseException as exc:
        status('failed',error=repr(exc));traceback.print_exc();raise


if __name__=='__main__':main()
