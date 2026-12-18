#!/usr/bin/env python3
"""Verify group membership, Adam update scales, LR floors and real MD steps."""
import json
from pathlib import Path
import subprocess
import sys

import torch
import yaml

from trajcast.finetuning.train_paper import make_optimizer
from trajcast.finetuning.assess import write_json


def main():
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    project=Path(__file__).resolve().parents[1];plan_path=project/'validation/quartz_low_lr_plan.json'
    plan=json.loads(plan_path.read_text());root=Path(plan['root']);checks=root/'cpu_checks';checks.mkdir(exist_ok=True)
    options=yaml.safe_load((project/'configs/quartz_low_lr.yaml').read_text())
    model=torch.nn.Module();model._encoding=torch.nn.Linear(2,2,bias=False)
    model._int_out=torch.nn.Module();model._int_out.LinearCompression=torch.nn.Linear(2,2,bias=False)
    model._int_out.LinearReadOut=torch.nn.Linear(2,2,bias=False)
    optimizer,minimums,audit=make_optimizer(model,options,'finetune')
    assert [group['name'] for group in optimizer.param_groups]==['backbone','md_head']
    assert [group['lr'] for group in optimizer.param_groups]==[1e-4,1e-3]
    assert minimums==[1e-6,1e-5]
    previous={name:parameter.detach().clone() for name,parameter in model.named_parameters()}
    for parameter in model.parameters():parameter.grad=torch.ones_like(parameter)
    optimizer.step()
    for name,parameter in model.named_parameters():
        expected=1e-4 if name.startswith('_encoding.') else 1e-3
        torch.testing.assert_close(previous[name]-parameter,torch.full_like(parameter,expected/(1+1e-8)),atol=1e-12,rtol=1e-8)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.8,patience=0,min_lr=minimums,eps=0.)
    for _ in range(60):scheduler.step(1.)
    assert [group['lr'] for group in optimizer.param_groups]==minimums
    original=yaml.safe_load((project/'configs/quartz_paper.yaml').read_text())
    uniform,_,_=make_optimizer(model,original,'scratch');assert len(uniform.param_groups)==1 and uniform.param_groups[0]['lr']==.01
    smoke=dict(options);smoke.update(num_workers=0,log_interval_steps=1)
    config=checks/'smoke.yaml';config.write_text(yaml.safe_dump(smoke))
    for fraction in ['full','half']:
        output=checks/f'ft_{fraction}'
        if not (output/'training_complete.json').exists():
            subprocess.run([sys.executable,'-u','-m','trajcast.finetuning.train_paper','--plan',str(plan_path),
                '--config',str(config),'--output',str(output),'--seed','43','--mode','finetune','--fraction',fraction,
                '--device','cpu','--epochs','1','--max-train-batches','1','--max-validation-batches','1'],check=True)
        metadata=json.loads((output/'run_config.json').read_text());complete=json.loads((output/'training_complete.json').read_text())
        checkpoint=torch.load(output/'final.pt',weights_only=True,map_location='cpu')
        assert complete['steps']==1 and complete['stop_reason']=='max_epochs'
        assert metadata['initial_optimizer_state_count']==0 and metadata['audit']['source_epoch']==500
        assert len(checkpoint['optimizer_state_dict']['param_groups'])==2
        groups=metadata['optimizer_parameter_groups'];assert [group['initial_learning_rate'] for group in groups]==[1e-4,1e-3]
        assert all(name.startswith(('_int_out.LinearCompression.','_int_out.LinearReadOut.')) for name in groups[1]['parameter_names'])
        assert not any('geometry_head' in name for group in groups for name in group['parameter_names'])
    write_json(checks/'checks_passed.json',{'passed':True,'adam_step_scales_verified':True,
        'parameter_groups_disjoint_and_complete':True,'independent_scheduler_floors_verified':True,
        'uniform_baseline_compatibility':True,'real_full_and_half_MD_updates':True,
        'source_epoch':500,'pretraining_geometry_heads_absent':True,'scientific_result':False})
    print((checks/'checks_passed.json').read_text(),flush=True)


if __name__=='__main__':main()
