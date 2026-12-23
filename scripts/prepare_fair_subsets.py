#!/usr/bin/env python3
"""Freeze nested MP20 structures and quartz pairs before any fraction training."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[1]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')
    return str(path),digest(path)


def main():
    pointer=PROJECT/'validation/fair_subsets_current.json'
    if pointer.exists():
        record=json.loads(pointer.read_text())
        for domain in ['mp20','quartz']:
            for item in record[domain]['fractions'].values():
                assert digest(Path(item['indices']))==item['indices_sha256']
        print('Existing pinned subsets verified:',record['root']);return
    from trajcast.finetuning.data import MDPairs,target_rms
    torch.set_num_threads(1)
    seed=20261216;plan=json.loads((PROJECT/'validation/quartz_paper_plan.json').read_text())
    cache=Path(plan['cache']);mp=Path('/mnt/shared-storage-gpfs2/ailab-omnimat-shared/zhangyusu/MP-20/cache_rc5_min8')
    source=json.loads((mp/'manifest.json').read_text());records=source['splits']['train']['records']
    ids=[r['structure_id'] for r in records];val_ids={r['structure_id'] for r in source['splits']['val']['records']}
    assert len(set(ids))==len(ids)==27136 and not set(ids)&val_ids
    root=Path('/mnt/shared-storage-gpfs2/ailab-omnimat-shared/zhangyusu/TrajCast-MD')/'fixed_subsets_seed20261216'
    root.mkdir(exist_ok=False)
    result={'seed':seed,'root':str(root),'created_at':dt.datetime.now(dt.timezone.utc).isoformat(),
            'model_seeds':[42],'policy':'Nested fixed training-only subsets; preserve original quartz50%; validation/test unchanged.',
            'mp20':{'cache':str(mp),'source_manifest_sha256':digest(mp/'manifest.json'),'fractions':{}},
            'quartz':{'cache':str(cache),'source_manifest_sha256':digest(cache/'manifest.json'),'fractions':{}}}
    order=np.random.default_rng(seed).permutation(len(records));previous=set()
    for percent,count in [(10,2714),(25,6784),(50,13568),(100,27136)]:
        indices=sorted(map(int,order[:count]));assert previous<=set(indices);previous=set(indices)
        path,sha=write(root/f'mp20/x{percent:03d}.json',indices)
        ids_path,ids_sha=write(root/f'mp20/x{percent:03d}_material_ids.json',[ids[i] for i in indices])
        result['mp20']['fractions'][str(percent)]={'count':count,'indices':path,'indices_sha256':sha,
                                                 'material_ids':ids_path,'material_ids_sha256':ids_sha}
    half_file=cache/'train_half_indices.json';half=json.loads(half_file.read_text());assert digest(half_file)==plan['half_indices_sha256']
    assert len(set(half))==2500
    subset_order=np.random.default_rng(seed).permutation(half).tolist()
    selections={'y010':sorted(map(int,subset_order[:500])),'y025':sorted(map(int,subset_order[:1250])),
                'half':half,'full':list(range(5000))}
    assert set(selections['y010'])<set(selections['y025'])<set(half)<set(selections['full'])
    for key,indices in selections.items():
        path=root/f'quartz/{key}.json'
        if key=='half':path.parent.mkdir(exist_ok=True);path.write_bytes(half_file.read_bytes());sha=digest(path)
        else:_,sha=write(path,indices)
        if key in ['half','full']:
            rms_file=cache/f'rms_{key}.json';rms=json.loads(rms_file.read_text())
        else:
            rms=target_rms(MDPairs(cache,'train',indices)).tolist();rms_file=root/f'quartz/rms_{key}.json';write(rms_file,rms)
        result['quartz']['fractions'][key]={'count':len(indices),'indices':str(path),'indices_sha256':sha,
               'rms_file':str(rms_file),'rms_sha256':digest(rms_file),'rms_values':rms}
        print('PINNED_QUARTZ',key,len(indices),sha,flush=True)
    write(root/'manifest.json',result);write(pointer,result)
    print('PINNED_MP20',[(k,v['count']) for k,v in result['mp20']['fractions'].items()],flush=True)
    print('FAIR_SUBSET_MANIFEST',root/'manifest.json',flush=True)


if __name__=='__main__':main()
