#!/usr/bin/env python3
"""Small real-data CPU checks before allocating the quartz study GPUs."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from trajcast.finetuning import train,assess
from trajcast.finetuning.data import MDPairs
from trajcast.pretraining.data import collate_geometry


def main():
    torch.set_num_threads(1)
    plan=json.loads(Path('configs/quartz_study.json').read_text());root=Path(plan['root']);cache=Path(plan['cache'])
    checks=root/'cpu_checks';checks.mkdir(exist_ok=True)
    data=MDPairs(cache,'train',[0,1]);record=data[0];original=collate_geometry([record.clone()])
    # Independent ASE cache vs torch-nl rebuilding after periodic wrapping.
    vectors=original.pos[original.edge_index[1]]-original.pos[original.edge_index[0]]+original.shifts
    def ordered(graph,dist):
        rows=np.column_stack((graph.edge_index.numpy().T,dist.numpy()))
        return rows[np.lexsort((rows[:,2],rows[:,1],rows[:,0]))]
    expected=ordered(original,vectors.norm(dim=-1))
    wrapped=collate_geometry([record.clone()]);cell=wrapped.cell[0]
    wrapped.pos=(wrapped.pos@torch.linalg.inv(cell)).remainder(1.)@cell
    wrapped.cutoff_radius=5.;wrapped.update_edge_index()
    actual=ordered(wrapped,(wrapped.pos[wrapped.edge_index[1]]-wrapped.pos[wrapped.edge_index[0]]+wrapped.shifts).norm(dim=-1))
    assert expected.shape==actual.shape,(expected.shape,actual.shape)
    np.testing.assert_allclose(expected,actual,atol=5e-5,rtol=1e-5)
    # Physical errors must survive in-place/replacement target normalization.
    class Oracle(torch.nn.Module):
        def __init__(self):
            super().__init__();self.rms_targets=torch.tensor([.07,.0036])
        def forward(self,item):
            item.target=torch.cat((item.displacements,item.update_velocities),-1)/self.rms_targets.repeat_interleave(3)
            item.displacements=item.displacements/self.rms_targets[0]
            item.update_velocities=item.update_velocities/self.rms_targets[1]
            return item
    errors=train.evaluate(Oracle(),train.batches(data,1,0)[0],torch.device('cpu'))
    assert errors['displacement_mae_A']<1e-8 and errors['velocity_mae_A_per_fs']<1e-9,errors
    for label,mode,fraction in [('ft_full','finetune','full'),('scratch_full','scratch','full'),
                                ('ft_half','finetune','half'),('scratch_half','scratch','half')]:
        print('CPU smoke '+label,flush=True)
        sys.argv=['train','--cache',str(cache),'--references',plan['reference'],
                  '--config',str(root/'cpu_smoke.yaml'),'--output',str(checks/label),
                  '--seed','43','--mode',mode,'--fraction',fraction,'--device','cpu',
                  '--steps','4','--validation-interval','4','--max-validation-batches','1']
        if not (checks/label/'training_complete.json').exists():train.main()
    for fraction in ['full','half']:
        ft=json.loads((checks/f'ft_{fraction}'/'run_config.json').read_text())
        sc=json.loads((checks/f'scratch_{fraction}'/'run_config.json').read_text())
        assert ft['audit']['md_readout_initial_sha256']==sc['audit']['md_readout_initial_sha256']
        assert ft['indices']==sc['indices'] and ft['rms_targets']==sc['rms_targets']
        assert (checks/f'ft_{fraction}'/'first_batches.json').read_bytes()==(checks/f'scratch_{fraction}'/'first_batches.json').read_bytes()
        assert not ft['initial_optimizer_state_count'] and not sc['initial_optimizer_state_count']
        assert ft['audit']['source_epoch']==500 and sc['audit']['source_checkpoint'] is None
        source=torch.load(json.loads(Path(plan['reference']).read_text())['seeds']['43']['checkpoint'],map_location='cpu',weights_only=True)
        assert ft['audit']['loaded_tensor_elements']==sum(t.numel() for t in source['backbone_state_dict'].values())
    # Real checkpoint deserialization and held-out inference, clearly marked partial.
    sys.argv=['assess','--checkpoint',str(checks/'ft_full'/'best.pt'),'--cache',str(cache),
              '--protocol',plan['protocol'],'--output',str(checks/'assessment_smoke'),
              '--device','cpu','--max-test-batches','1','--skip-rollouts']
    assess.main()
    result={'passed':True,'periodic_edges_compared':len(expected),'oracle_errors':errors,
            'real_training_cases':4,'optimizer_updates_per_case':4,'paired_heads_and_data_order':True,
            'checkpoint_inference':True,'scientific_result':False}
    assess.write_json(checks/'checks_passed.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
