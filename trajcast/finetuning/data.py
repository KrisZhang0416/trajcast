"""Verified official MD pairs, cached periodic graphs, and fixed half subsets."""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import re
import time

from ase.data import atomic_numbers, atomic_masses
from ase.neighborlist import primitive_neighbor_list
import numpy as np
import torch
from torch.utils.data import Dataset

from trajcast.data.atomic_graph import AtomicGraph


def raw_frames(path):
    with Path(path).open() as stream:
        index=0
        while line:=stream.readline():
            if not line.strip():continue
            n=int(line); header=stream.readline()
            prop=re.search(r'Properties=([^\s]+)',header).group(1)
            if prop!='species:S:1:pos:R:3:velocities:R:3:displacements:R:3:update_velocities:R:3':
                raise ValueError('Unexpected MD property ordering')
            cell=np.fromstring(re.search(r'Lattice="([^"]+)"',header).group(1),sep=' ').reshape(3,3)
            if re.search(r'pbc="([^"]+)"',header).group(1).split()!=['T','T','T']:
                raise ValueError('Quartz must have periodic boundaries')
            dt=float(re.search(r'timestep=([^\s]+)',header).group(1))
            rows=[stream.readline().split() for _ in range(n)]
            if any(len(row)!=13 for row in rows):raise ValueError('Truncated/invalid atomic record')
            z=np.array([atomic_numbers[row[0]] for row in rows],dtype=np.int64)
            values=np.array([row[1:] for row in rows],dtype=np.float64)
            if n!=162 or dt!=30. or not np.isfinite(values).all():raise ValueError('Invalid quartz sample')
            yield index,z,cell,values
            index+=1


def make_record(index,z,cell,values,mapper,cutoff,dtype=torch.float32):
    pos=values[:,:3]
    src,dst,shifts=primitive_neighbor_list('ijS',[True]*3,cell,pos,cutoff,self_interaction=False)
    d=np.linalg.norm(pos[dst]-pos[src]+shifts@cell,axis=-1)
    if len(d)==0 or d.min()<1e-6:raise ValueError('Invalid periodic graph')
    masses=atomic_masses[z]
    record={'pos':torch.tensor(pos,dtype=dtype),'cell':torch.tensor(cell,dtype=dtype).unsqueeze(0),
            'pbc':torch.tensor([[True]*3]),'edge_index':torch.tensor(np.stack((src,dst)),dtype=torch.long),
            'shifts':torch.tensor(shifts@cell,dtype=dtype),'atomic_numbers':torch.tensor(z).reshape(-1,1),
            'atom_types':torch.tensor([mapper[int(a)] for a in z]).reshape(-1,1),
            'atomic_masses':torch.tensor(masses,dtype=dtype).reshape(-1,1),
            'total_mass':torch.tensor([masses.sum()],dtype=dtype),
            'velocities':torch.tensor(values[:,3:6],dtype=dtype),
            'displacements':torch.tensor(values[:,6:9],dtype=dtype),
            'update_velocities':torch.tensor(values[:,9:12],dtype=dtype),
            'timestep':torch.tensor([30.],dtype=dtype),'frame_id':torch.tensor([index])}
    audit={'temperature_K':float((masses[:,None]*values[:,3:6]**2).sum()/((3*len(z)-3)*8.314462618e-7)),
           'com_velocity_max':float(np.abs((masses[:,None]*values[:,3:6]).sum(0)/masses.sum()).max()),
           'minimum_distance_A':float(d.min()),'max_displacement_A':float(np.linalg.norm(values[:,6:9],axis=-1).max())}
    return record,audit


class MDPairs(Dataset):
    def __init__(self,cache,split,indices=None):
        self.root=Path(cache);self.manifest=json.loads((self.root/'manifest.json').read_text())
        all_records=self.manifest['splits'][split]
        self.indices=list(range(len(all_records))) if indices is None else list(map(int,indices))
        self.records=[all_records[i] for i in self.indices]
        self.draws=1;self.shards=OrderedDict()

    def __len__(self):return len(self.records)

    def __getstate__(self):
        state=self.__dict__.copy();state['shards']=OrderedDict();return state

    def record(self,index):
        meta=self.records[index];name=meta['shard']
        if name not in self.shards:
            self.shards[name]=torch.load(self.root/name,map_location='cpu',weights_only=True)
            # Quartz fits in worker RAM; retaining shards avoids random shared-
            # filesystem reads at every shuffled batch.
            if len(self.shards)>128:self.shards.popitem(last=False)
        self.shards.move_to_end(name)
        return self.shards[name][meta['offset']]

    def __getitem__(self,index):
        return AtomicGraph(**{k:v.clone() if isinstance(v,torch.Tensor) else v
                              for k,v in self.record(index).items()})


def target_rms(dataset):
    sums=torch.zeros(2,dtype=torch.float64);counts=0
    for i in range(len(dataset)):
        data=dataset.record(i)
        for k,name in enumerate(['displacements','update_velocities']):sums[k]+=data[name].double().square().sum()
        counts+=data['displacements'].numel()
    return (sums/counts).sqrt().clamp_min(1e-8).to(data['displacements'].dtype)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,required=True);parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--references',type=Path,required=True);parser.add_argument('--subset-seed',type=int,default=20261216)
    parser.add_argument('--precision',type=int,choices=[32,64],default=32)
    args=parser.parse_args();torch.set_num_threads(1)
    if args.cache.exists() and any(args.cache.iterdir()):raise FileExistsError('Refusing to replace MD cache')
    args.cache.mkdir(parents=True)
    reference=json.loads(args.references.read_text());mapper={int(k):v for k,v in reference['atom_type_mapper'].items()}
    download=json.loads((args.raw/'download_manifest.json').read_text());cutoff=reference['model_config']['edge_cutoff']
    manifest={'version':'quartz-pairs-rc5-v1','precision':args.precision,'complete':False,'cutoff':cutoff,'atom_type_mapper':mapper,
              'units':{'length':'Angstrom','time':'fs','mass':'amu'},'timestep_fs':30.,
              'source_revision':download['revision'],'source_files':{},'splits':{},'audit':{}}
    started=time.perf_counter()
    for split,expected in [('train',5000),('val',1250),('test',1000)]:
        path=args.raw/'quartz'/f'{split}.extxyz';digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=download['files'][f'quartz/{split}.extxyz']['sha256']:raise ValueError('Raw MD file hash differs')
        manifest['source_files'][split]={'path':str(path),'sha256':digest}
        folder=args.cache/split;folder.mkdir();rows=[];pending=[];audits=[]
        def flush():
            if not pending:return
            name=f'{split}/shard-{len(rows)//64:05d}.pt';torch.save(pending,args.cache/name)
            for offset,record in enumerate(pending):
                rows.append({'shard':name,'offset':offset,'frame_id':int(record['frame_id'][0]),
                             'structure_id':f"{split}:{int(record['frame_id'][0])}",
                             'n_atoms':len(record['pos']),'n_edges':record['edge_index'].shape[1],'n_queries':0})
            pending.clear()
        for index,z,cell,values in raw_frames(path):
            record,audit=make_record(index,z,cell,values,mapper,cutoff,torch.float64 if args.precision==64 else torch.float32);pending.append(record);audits.append(audit)
            if len(pending)==64:flush()
            if (index+1)%500==0:print(json.dumps({'split':split,'prepared':index+1}),flush=True)
        flush()
        if len(rows)!=expected:raise ValueError('Official split frame count differs')
        manifest['splits'][split]=rows
        manifest['audit'][split]={key:{'min':min(a[key] for a in audits),'max':max(a[key] for a in audits),
                                      'mean':float(np.mean([a[key] for a in audits]))} for key in audits[0]}
    half=sorted(np.random.default_rng(args.subset_seed).choice(5000,2500,replace=False).tolist())
    half_text=json.dumps(half)+'\n';(args.cache/'train_half_indices.json').write_text(half_text)
    manifest['subset_seed']=args.subset_seed;manifest['half_indices_sha256']=hashlib.sha256(half_text.encode()).hexdigest()
    manifest['complete']=True;manifest['preparation_seconds']=time.perf_counter()-started
    (args.cache/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for label,ids in [('full',None),('half',half)]:
        rms=target_rms(MDPairs(args.cache,'train',ids))
        (args.cache/f'rms_{label}.json').write_text(json.dumps(rms.tolist())+'\n')
    print(json.dumps({'complete':True,'seconds':manifest['preparation_seconds'],'train':5000,'half':2500,'val':1250,'test':1000}),flush=True)


if __name__=='__main__':main()
