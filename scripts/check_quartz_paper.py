#!/usr/bin/env python3
"""Small real-data checks: raw float64 labels, fresh Adam, no early stopping."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import yaml

from trajcast.finetuning import train_paper,paper_assess
from trajcast.finetuning.assess import write_json
from trajcast.finetuning.data import MDPairs,raw_frames
from trajcast.model.forecast_tools import Temperature
from trajcast.pretraining.data import collate_geometry
from trajcast.utils.misc import GLOBAL_DEVICE


def main():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);GLOBAL_DEVICE.device='cpu'
    plan_path=Path('validation/quartz_paper_plan.json');plan=json.loads(plan_path.read_text());root=Path(plan['root'])
    checks=root/'cpu_checks';checks.mkdir(exist_ok=True)
    cache=Path(plan['cache']);data=MDPairs(cache,'train',[0]);record=data[0]
    _,z,cell,raw=next(raw_frames(Path(plan['raw'])/'quartz/train.extxyz'))
    for field,start in [('pos',0),('velocities',3),('displacements',6),('update_velocities',9)]:
        value=getattr(record,field);assert value.dtype==torch.float64
        np.testing.assert_array_equal(value.numpy(),raw[:,start:start+3])
    assert json.loads((cache/'train_half_indices.json').read_text())==json.loads((Path(json.loads(Path('validation/quartz_study_plan.json').read_text())['cache'])/'train_half_indices.json').read_text())
    options=yaml.safe_load(Path('configs/quartz_paper.yaml').read_text())
    assert options['max_epochs']==1500 and options['early_stopping_enabled'] is False
    options.update(num_workers=0,log_interval_steps=1,early_stopping_patience_epochs=0)
    config=checks/'cpu.yaml';config.write_text(yaml.safe_dump(options))
    for label,mode,fraction in [('ft_full','finetune','full'),('scratch_full','scratch','full'),('ft_half','finetune','half'),('scratch_half','scratch','half')]:
        output=checks/label
        print('CPU paper check '+label,flush=True)
        if not (output/'training_complete.json').exists():
            sys.argv=['train','--plan',str(plan_path),'--config',str(config),'--output',str(output),
                '--seed','43','--mode',mode,'--fraction',fraction,'--device','cpu','--epochs','2',
                '--max-train-batches','2','--max-validation-batches','1']
            # Isolate autograd/JIT allocations between real-data smoke cases.
            command=[sys.executable,'-u','-m','trajcast.finetuning.train_paper',*sys.argv[1:]]
            if (output/'latest.pt').exists():command+=['--resume',str(output/'latest.pt')]
            subprocess.run(command,check=True)
        complete=json.loads((output/'training_complete.json').read_text())
        assert complete['completed_epochs']==2 and complete['steps']==4 and complete['stop_reason']=='max_epochs',complete
        checkpoint=torch.load(output/'final.pt',map_location='cpu',weights_only=True)
        assert all(value.dtype==torch.float64 for value in checkpoint['model_state_dict'].values() if value.is_floating_point())
        optimizer=checkpoint['optimizer_state_dict'];assert optimizer['param_groups'][0]['amsgrad'] is True
        assert optimizer['param_groups'][0]['weight_decay']==0.
        assert all('max_exp_avg_sq' in state for state in optimizer['state'].values())
    for fraction in ['full','half']:
        ft=checks/f'ft_{fraction}';sc=checks/f'scratch_{fraction}'
        a=json.loads((ft/'run_config.json').read_text());b=json.loads((sc/'run_config.json').read_text())
        for key in ['indices','rms_targets','options','half_indices_sha256']:assert a[key]==b[key]
        assert a['audit']['md_readout_initial_sha256']==b['audit']['md_readout_initial_sha256']
        assert (ft/'first_batches.json').read_bytes()==(sc/'first_batches.json').read_bytes()
        assert a['initial_optimizer_state_count']==b['initial_optimizer_state_count']==0
    model,meta=paper_assess.load_model(checks/'ft_full/final.pt',torch.device('cpu'))
    first=collate_geometry([record.clone()]);wrapped=collate_geometry([record.clone()])
    matrix=wrapped.cell[0];wrapped.pos=(wrapped.pos@torch.linalg.inv(matrix)).remainder(1.)@matrix
    wrapped.cutoff_radius=5.;wrapped.update_edge_index()
    with torch.no_grad():torch.testing.assert_close(model(first).target,model(wrapped).target,atol=1e-8,rtol=1e-8)
    class FixedPositions(torch.nn.Module):
        edge_cutoff=torch.tensor(5.);rms_targets=torch.tensor([.07,.0036])
        def forward(self,item):
            item.target=torch.cat((torch.zeros_like(item.velocities),item.velocities),-1)/self.rms_targets.repeat_interleave(3)
            return item
    smoke=deepcopy(options);smoke.update(rollout_equilibration_steps=2,rollout_production_steps=64,
        rollout_gate_steps=2,rollout_positions_save_every=10,minimum_distance_A=.7,maximum_step_displacement_A=4.)
    summary=paper_assess.trajectory(FixedPositions(),record,smoke,torch.device('cpu'),checks/'trajectory',0)
    assert summary['status']=='completed' and summary['production_frames']==64 and summary['vdos']['available'],summary
    stored=paper_assess.ChunkedVelocities(checks/'trajectory')
    assert stored.shape==(64,162,3) and stored[0:64].shape==(64,162,3)
    # A synthetic sinusoid establishes physical frequency units and species normalization.
    dt=30.;n=2048;k=64;t=np.arange(n);wave=np.sin(2*np.pi*k*t/n)
    synthetic=np.broadcast_to(wave[:,None,None],(n,162,3)).copy()
    spec=paper_assess.spectrum(synthetic,z,dt,checks/'known_frequency.npz')
    arrays=np.load(checks/'known_frequency.npz');frequency=arrays['frequency_cm_inverse'];target=k/(n*dt*1e-15)/29979245800.
    for element in ['O','Si']:
        assert abs(frequency[np.argmax(arrays[element])]-target)<1e-8
        integral=np.sum(.5*(arrays[element][1:]+arrays[element][:-1])*np.diff(frequency))
        assert abs(integral-1)<1e-8
    # Public released weights must deserialize strictly against the current code.
    official=Path(plan['official_control']);released,_=paper_assess.load_model(official/'state_dict_e3nn.pt',torch.device('cpu'),official/'config_e3nn.yaml')
    heldout=paper_assess.OfficialPairs(cache,'test');sample=collate_geometry([heldout[0]])
    with torch.no_grad():assert torch.isfinite(released(sample).target).all()
    result={'passed':True,'precision':64,'raw_labels_exact':True,'paper_adam_amsgrad':True,
        'early_stopping_disabled_tested':True,'paired_heads_and_sample_order':True,'four_training_cases':True,
        'periodic_predictions_invariant':True,'trajectory_velocity_every_step':True,'vdos_frequency_units_tested':True,
        'official_checkpoint_loads':True,'scientific_result':False}
    write_json(checks/'checks_passed.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
