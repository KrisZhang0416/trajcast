#!/usr/bin/env python3
"""Verify thermostat units, periodic prediction invariance and rollout persistence."""
import json
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch

from trajcast.finetuning import assess
from trajcast.finetuning.data import MDPairs
from trajcast.model.forecast_tools import Temperature
from trajcast.model.models import EfficientTrajCastModel
from trajcast.pretraining.data import collate_geometry
from trajcast.utils.misc import GLOBAL_DEVICE


def main():
    torch.set_num_threads(1);GLOBAL_DEVICE.device='cpu'
    plan=json.loads(Path('configs/quartz_study.json').read_text());root=Path(plan['root'])
    dataset=MDPairs(plan['cache'],'train',[0]);record=dataset[0]
    temperature=Temperature('real',162,3)
    t=temperature.from_velocities_masses(record.velocities,record.atomic_masses)
    expected=float((record.atomic_masses.double()*record.velocities.double().square()).sum()/((3*162-3)*8.314462618e-7))
    assert abs(t-expected)<.001,(t,expected)
    checkpoint=torch.load(root/'cpu_checks/ft_full/final.pt',weights_only=True)
    model=EfficientTrajCastModel(config=checkpoint['model_config'],rms_targets=checkpoint['rms_targets'].tolist())
    model.load_state_dict(checkpoint['model_state_dict']);model.eval()
    original=collate_geometry([record.clone()]);wrapped=collate_geometry([record.clone()])
    cell=wrapped.cell[0];wrapped.pos=(wrapped.pos@torch.linalg.inv(cell)).remainder(1.)@cell
    wrapped.cutoff_radius=5.;wrapped.update_edge_index()
    with torch.no_grad():
        torch.testing.assert_close(model(original).target,model(wrapped).target,atol=1e-5,rtol=1e-4)
    class FixedPositionDynamics(torch.nn.Module):
        config={'edge_cutoff':5.}
        rms_targets=torch.tensor([.07,.0036])
        def forward(self,data):
            data.target=torch.cat((torch.zeros_like(data.velocities),data.velocities),-1)/self.rms_targets.repeat_interleave(3)
            return data
    protocol=deepcopy(json.loads(Path(plan['protocol']).read_text()))
    protocol.update(max_steps=2,short_steps=1,save_every=1)
    output=root/'cpu_checks/rollout_smoke';output.mkdir(exist_ok=True)
    summary=assess.rollout(FixedPositionDynamics(),record,protocol,torch.device('cpu'),output,0)
    assert summary['status']=='completed' and summary['short_check']['passed'],summary
    arrays=np.load(output/'trajectory.npz');assert arrays['positions'].shape==(3,162,3)
    assert np.isfinite(arrays['velocities']).all() and len(summary['structure'])==5
    assert arrays['history'].shape==(2,5)
    result={'passed':True,'temperature_K':t,'independent_temperature_K':expected,
            'periodic_prediction_invariant':True,'thermostat_and_serialization':True,
            'rollout_steps':2,'scientific_result':False}
    assess.write_json(root/'cpu_checks/rollout_checks_passed.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
