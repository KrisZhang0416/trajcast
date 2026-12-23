#!/usr/bin/env python3
"""Freeze source and the exact quartz plan before putting GPU scans in queues."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

PROJECT=Path(__file__).resolve().parents[1]


def main():
    registry_path=PROJECT/'validation/gpu_workspaces_current.json'
    registry=json.loads(registry_path.read_text());root=Path(registry['root'])
    source=root/'benchmark_source'
    source.mkdir(exist_ok=False)
    paths=[]
    for folder in ('trajcast','scripts','configs'):
        paths.extend(p for p in (PROJECT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.sh','.yaml','.json'))
    paths.extend(PROJECT/name for name in ('experiment_execution.md','validation/gpu_workspaces_current.json'))
    hashes={}
    for src in sorted(set(paths)):
        rel=src.relative_to(PROJECT);dst=source/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst);hashes[str(rel)]=hashlib.sha256(dst.read_bytes()).hexdigest()
    plan=json.loads((PROJECT/'validation/quartz_paper_plan.json').read_text())
    plan['benchmark_only']=True;plan['benchmark_source']=str(source)
    plan['deviations']+=['Physical batch size measured independently of the historical batch2 study.']
    dst=source/'configs/benchmark_quartz_plan.json';dst.write_text(json.dumps(plan,indent=2)+'\n')
    hashes[str(dst.relative_to(source))]=hashlib.sha256(dst.read_bytes()).hexdigest()
    record={'created_at':dt.datetime.now(dt.timezone.utc).isoformat(),'source':str(source),'sha256':hashes,
            'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROJECT,text=True).strip(),
            'git_diff_sha256':hashlib.sha256(subprocess.check_output(['git','diff'],cwd=PROJECT)).hexdigest(),
            'purpose':'Four-device quartz batch throughput scan and numerical checks; no formal1500ep rerun.'}
    (root/'benchmark_source_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    registry['benchmark_source']=str(source);registry['benchmark_source_manifest']=str(root/'benchmark_source_manifest.json')
    registry['worker_implementation_sha256']=hashlib.sha256(Path(registry['worker_implementation']).read_bytes()).hexdigest()
    registry_path.write_text(json.dumps(registry,indent=2)+'\n')
    print(source)


if __name__=='__main__':main()
