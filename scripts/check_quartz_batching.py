#!/usr/bin/env python3
"""Check per-graph prediction/gradient equivalence and common-device selection."""
import json
from pathlib import Path
import sys
import torch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from quartz_batch_policy import select_common
from trajcast.finetuning.data import MDPairs
from trajcast.model.models import EfficientTrajCastModel
from trajcast.pretraining.data import collate_geometry


def main():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(43)
    plan=json.loads((PROJECT/'validation/quartz_paper_plan.json').read_text())
    registry=json.loads(Path(plan['reference']).read_text());config=dict(registry['model_config']);config['precision']=64
    model=EfficientTrajCastModel(config=config,rms_targets=[.07,.0036])
    data=MDPairs(plan['cache'],'train',[0,1,2,3])
    def batch(indices):return collate_geometry([data[i] for i in indices])
    with torch.no_grad():
        together=model(batch(range(4))).target
        separate=torch.cat([model(batch([i])).target for i in range(4)])
        torch.testing.assert_close(together,separate,atol=1e-10,rtol=1e-8)
    def backward(indices,weight):
        item=batch(indices);target=torch.cat((item.displacements,item.update_velocities),-1)/model.rms_targets.repeat_interleave(3)
        (weight*(model(item).target-target).square().mean()).backward()
    backward(range(4),1.)
    grads={n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True);backward([0,1],.5);backward([2,3],.5)
    for n,p in model.named_parameters():
        if n in grads:torch.testing.assert_close(p.grad,grads[n],atol=1e-10,rtol=1e-7)
    def row(b,s,u):return {'batch_size':b,'workers':2,'status':'passed','samples_per_second':s,
                          'utilization_mean_pct':u,'peak_reserved_bytes':50}
    reports=[{'complete':True,'device':{'total_memory':100},'candidates':[row(2,5,70),row(4,10,92),row(8,10.3,99)]} for _ in range(4)]
    assert select_common(reports)['selection']['batch_size']==4
    assert select_common(reports[:3])['status']=='waiting_for_four_reports'
    reports[0]['candidates'][1]['status']='oom'
    assert select_common(reports)['selection']['batch_size']==8
    for r in reports:
        for c in r['candidates']:c['utilization_mean_pct']=70
    assert select_common(reports)['target_reached_on_all_devices'] is False
    result={'passed':True,'batched_predictions_equal_individual':True,'gradient_mean_equivalence':True,
            'four_device_selection_and_missing_report_and_oom_checked':True,'precision':64}
    (PROJECT/'validation/quartz_batching_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
