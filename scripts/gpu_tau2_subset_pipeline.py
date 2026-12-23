#!/usr/bin/env python3
"""One serial X-specific pipeline inside a persistent GPU workspace."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback


def save(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--case',choices=['x050','x025','x010'],required=True)
    a=p.parse_args();study=json.loads(a.study.read_text());case=study['cases'][a.case]
    out=Path(case['output']);project=Path(study['project']);status=out/'status.json'
    def state(stage,**kw):
        record={'stage':stage,'x_percent':case['x_percent'],'seed':42,'tau':2,
                'updated_at':datetime.now(timezone.utc).isoformat(),**kw}
        save(status,record);print(json.dumps(record),flush=True)
    def run(cmd,log):
        print(json.dumps({'command':cmd,'log':str(log)}),flush=True)
        with log.open('a') as stream:
            subprocess.run(cmd,cwd=project,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        state('validating_inputs')
        if digest(study['subset_manifest'])!=study['subset_manifest_sha256']:
            raise ValueError('Subset manifest changed')
        subset=case['mp20_subset']
        if digest(subset['indices'])!=subset['indices_sha256']:
            raise ValueError('MP20 indices changed')
        for ft in case['finetunes'].values():
            m=ft['subset']
            if digest(m['indices'])!=m['indices_sha256'] or digest(m['rms_file'])!=m['rms_sha256']:
                raise ValueError('Quartz subset or normalization changed')
        source_hashes=json.loads((a.study.parent/'source_manifest.json').read_text())
        for rel,sha in source_hashes.items():
            if digest(project/rel)!=sha:raise ValueError('Frozen source changed: '+rel)
        import torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        save(out/'runtime.json',{'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),
             'total_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
             'python':sys.executable,'project':str(project)})
        checkpoint=out/'pretraining/epoch1000.pt'
        if not checkpoint.exists():
            state('pretraining',epochs=1000,train_structures=subset['count'],initialization='random')
            run([sys.executable,'-u','-m','trajcast.pretraining.train_temporal',
                 '--config',study['pretrain_config'],'--from-scratch','--seed','42','--device','cuda',
                 '--train-indices',subset['indices'],'--output',str(out/'pretraining')],out/'pretraining.log')
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if (ck.get('stage_epoch_completed')!=1000 or ck.get('seed')!=42 or
            ck.get('initialization_mode')!='random' or ck.get('source_epoch')!=0 or
            ck.get('temporal_config',{}).get('times_fs')!=[0.,5.,10.] or
            ck.get('train_indices_sha256')!=subset['indices_sha256'] or ck.get('train_structures')!=subset['count']):
            raise ValueError('Pretraining checkpoint epoch/seed/times/subset mismatch')
        ref=json.loads((out/'references_pending.json').read_text())
        ref['seeds']['42']['sha256']=digest(checkpoint)
        save(out/'references.json',ref)
        save(out/'pretraining_verified.json',{'checkpoint':str(checkpoint),'sha256':ref['seeds']['42']['sha256'],
              'epoch':1000,'tau':2,'seed':42,'train_indices_sha256':subset['indices_sha256']})
        del ck
        for name,ft in case['finetunes'].items():
            target=Path(ft['output']);target.mkdir(exist_ok=True)
            completed=target/'training/training_complete.json'
            if not completed.exists():
                state('finetuning',y=name,epochs=1000,train_structures=ft['subset']['count'],backbone_lr=.01,md_head_lr=.01)
                run([sys.executable,'-u','-m','trajcast.finetuning.train_paper',
                     '--plan',str(out/'plan.json'),'--config',study['ft_config'],'--seed','42',
                     '--mode','finetune','--fraction',ft['fraction'],'--device','cuda',
                     '--output',str(target/'training')],target/'training.log')
            done=json.loads(completed.read_text())
            cfg=json.loads((target/'training/run_config.json').read_text())
            if done.get('completed_epochs')!=1000 or done.get('stop_reason')!='max_epochs':
                raise ValueError('Fine-tuning did not finish all 1000 epochs')
            if cfg['audit'].get('source_sha256')!=ref['seeds']['42']['sha256'] or cfg['audit'].get('source_tau')!=2:
                raise ValueError('Fine-tune used the wrong checkpoint')
            if cfg['indices']!=json.loads(Path(ft['subset']['indices']).read_text()):
                raise ValueError('Fine-tune subset differs from pinned indices')
        # Finish all four requested training runs before their long rollout assessments.
        for name,ft in case['finetunes'].items():
            target=Path(ft['output']);marker=target/'assessment_done.json'
            if marker.exists():continue
            state('assessment_100ps',y=name,replicas=3)
            run([sys.executable,'-u','-m','trajcast.finetuning.paper_assess',
                 '--plan',str(out/'plan.json'),'--config',study['ft_config'],
                 '--checkpoint',str(target/'training/best.pt'),'--output',str(target/'assessment_100ps'),
                 '--replicas','3','--equilibration-steps','100','--production-steps','3334'],target/'assessment.log')
            save(marker,{'completed_at':datetime.now(timezone.utc).isoformat()})
        state('completed',pretraining_epochs=1000,finetunes=list(case['finetunes']),persistent_workspace_retained=True)
    except BaseException as exc:
        state('failed',error=repr(exc));traceback.print_exc();raise


if __name__=='__main__':main()
