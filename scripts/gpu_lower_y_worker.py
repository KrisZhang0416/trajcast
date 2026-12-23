#!/usr/bin/env python3
"""Fixed Y25/10 quartz controls: shared scratch,tau0FT,tau2FT,seed42."""
import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import yaml

PROJECT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--slot',type=int,required=True)
    args=p.parse_args();study=json.loads(args.study.read_text());job=next(j for j in study['jobs'] if j['slot']==args.slot)
    output=Path(job['output']);output.mkdir(parents=True,exist_ok=True);root=Path(study['root'])
    adoption=json.loads(Path(study['tau0_adopted_batch']).read_text());batch=adoption['batch_size']
    for fraction in ('y025','y010'):
        for label,mode,tau in [('scratch','scratch',None),('tau0_ft','finetune',0),('tau2_ft','finetune',2)]:
            folder=output/fraction/label;folder.mkdir(parents=True,exist_ok=True)
            template='formal_scratch.yaml' if mode=='scratch' else 'formal_finetune.yaml'
            config=yaml.safe_load((Path(study['tau0_root'])/'configs'/template).read_text());config['max_epochs']=1000
            cfg=folder/'config.yaml';cfg.write_text(yaml.safe_dump(config,sort_keys=False))
            plan=root/'configs/plan_tau0.json' if tau in (None,0) else root/'configs/plan.json'
            control=folder/'control.json';control.write_text(json.dumps({'max_epochs':1000,'pause_after_epoch':False})+'\n')
            status={'stage':'training','fraction':fraction,'mode':mode,'source_tau':tau,'source_epoch':1000 if mode=='finetune' else None,
                    'seed':42,'batch_size':batch,'epochs':1000,'updated_at':dt.datetime.now(dt.timezone.utc).isoformat()}
            (output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
            with (folder/'run.log').open('w') as stream:
                subprocess.run([sys.executable,'-u','-m','trajcast.finetuning.train_paper','--plan',str(plan),'--config',str(cfg),
                    '--mode',mode,'--seed','42','--fraction',fraction,'--output',str(folder/'training'),
                    '--device','cuda','--control-file',str(control)],cwd=PROJECT,stdout=stream,stderr=subprocess.STDOUT,check=True)
            done=json.loads((folder/'training/training_complete.json').read_text())
            if done['stop_reason']=='user_requested_pause':return
            with (folder/'assessment.log').open('w') as stream:
                subprocess.run([sys.executable,'-u','-m','trajcast.finetuning.paper_assess','--plan',str(plan),'--config',str(cfg),
                    '--checkpoint',str(folder/'training/best.pt'),'--output',str(folder/'assessment_100ps'),
                    '--replicas','3','--equilibration-steps','100','--production-steps','3334'],cwd=PROJECT,
                    stdout=stream,stderr=subprocess.STDOUT,check=True)
    (output/'status.json').write_text(json.dumps({'stage':'completed','seed':42,'fractions':['y025','y010'],'cases':6},indent=2)+'\n')


if __name__=='__main__':main()
