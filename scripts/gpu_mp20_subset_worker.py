#!/usr/bin/env python3
"""Reserved GPU: seed42,tau0, nested MP20 X50/25/10 pretraining1000ep each."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import yaml

PROJECT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--slot',type=int,required=True)
    args=p.parse_args();study=json.loads(args.study.read_text());job=next(j for j in study['jobs'] if j['slot']==args.slot)
    root=Path(job['output']);root.mkdir(parents=True,exist_ok=True)
    subsets=json.loads(Path(study['subset_manifest']).read_text())
    for x in [50,25,10]:
        subset=subsets['mp20']['fractions'][str(x)];indices=Path(subset['indices'])
        if hashlib.sha256(indices.read_bytes()).hexdigest()!=subset['indices_sha256']:raise ValueError('Pretraining subset changed')
        config=yaml.safe_load((PROJECT/'configs/pretrain_mp20.yaml').read_text())
        config['data']['train_indices_file']=str(indices)
        config['data']['x_percent']=x
        config['training'].update(seed=42,epochs=1000,output=str(root/f'x{x:03d}'),num_workers=4)
        path=root/f'x{x:03d}.yaml';path.write_text(yaml.safe_dump(config,sort_keys=False))
        (root/'status.json').write_text(json.dumps({'stage':'pretraining','x_percent':x,'tau':0,'seed':42,
            'epochs':1000,'subset_count':subset['count'],'subset_sha256':subset['indices_sha256'],
            'updated_at':dt.datetime.now(dt.timezone.utc).isoformat()},indent=2)+'\n')
        with (root/f'x{x:03d}.log').open('w') as stream:
            subprocess.run([sys.executable,'-u','-m','trajcast.pretraining.train','--config',str(path),
                '--device','cuda','--epochs','1000','--save-epochs','250','500','750','1000'],cwd=PROJECT,
                stdout=stream,stderr=subprocess.STDOUT,check=True)
        if not (root/f'x{x:03d}/epoch1000.pt').exists():raise RuntimeError('Missing completed pretraining checkpoint')
    (root/'status.json').write_text(json.dumps({'stage':'completed','x_percent':[50,25,10],'tau':0,'seed':42},indent=2)+'\n')


if __name__=='__main__':main()
