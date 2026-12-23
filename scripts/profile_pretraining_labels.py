#!/usr/bin/env python3
"""Attribute MP20 online label cost and compare GPU data-pipeline counterfactuals.

Profiling only: does not change any live training or its cached labels.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import cProfile
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import platform
import pstats
import sys
import time
from unittest.mock import patch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


class Timers:
    def __init__(self):self.values=defaultdict(list)
    def wrap(self,name,function):
        def timed(*args,**kwargs):
            start=time.perf_counter()
            try:return function(*args,**kwargs)
            finally:self.values[name].append(time.perf_counter()-start)
        return timed
    def summary(self):
        import numpy as np
        return {k:{'calls':len(v),'seconds':sum(v),'mean_ms':1000*np.mean(v),
                   'median_ms':1000*np.median(v),'p95_ms':1000*np.percentile(v,95)} for k,v in self.values.items()}


def datasets(config):
    from trajcast.pretraining.data import CachedGeometryDataset
    from trajcast.pretraining.temporal import TemporalGeometryDataset
    common={'cache_dir':config['data']['cache_dir'],'split':'train','draws':config['data']['draws_per_epoch'],
            'seed':42,'temperature':config['data']['temperature']}
    return CachedGeometryDataset(**common),TemporalGeometryDataset(**common,times=(0.,5.,10.))


def measure_samples(dataset,indices,timers,temporal):
    import trajcast.pretraining.data as data
    import trajcast.pretraining.temporal as future
    import ase
    with ExitStack() as stack:
        for module,name,label in [(data,'sample_velocities','velocity_sampling'),
                (data,'derivative_labels','current_derivative')]:
            stack.enter_context(patch.object(module,name,timers.wrap(label,getattr(module,name))))
        if temporal:
            for name,label in [('moved_labels','future_total_inclusive'),('Atoms','future_atoms_init'),
                  ('primitive_neighbor_list','future_neighbor_rebuild'),('edge_geometry','future_radial_geometry'),
                  ('query_layout','future_query_layout'),('static_labels','future_static_cpq'),
                  ('derivative_labels','future_derivative')]:
                stack.enter_context(patch.object(future,name,timers.wrap(label,getattr(future,name))))
            stack.enter_context(patch.object(ase.Atoms,'wrap',timers.wrap('future_periodic_wrap',ase.Atoms.wrap)))
        start=time.perf_counter()
        for index in indices:
            one=time.perf_counter();item=dataset[index]
            timers.values['sample_total'].append(time.perf_counter()-one)
        elapsed=time.perf_counter()-start
    return elapsed


def cpu(args):
    import numpy as np
    import torch
    import yaml
    torch.set_default_dtype(torch.float32);torch.set_num_threads(1)
    config=yaml.safe_load(args.config.read_text());static,temporal=datasets(config)
    selected=np.random.default_rng(20261218).choice(len(static.records),min(args.structures,len(static.records)),replace=False).tolist()
    selected.sort(key=lambda i:(static.records[i]['shard'],i))
    records={};loads=[];last_shard=None
    started=time.perf_counter()
    for index in selected:
        shard=static.records[index]['shard'];start=time.perf_counter();records[index]=static.record(index)
        loads.append({'record_index':index,'shard':shard,'new_shard':shard!=last_shard,'seconds':time.perf_counter()-start})
        last_shard=shard
    io_seconds=time.perf_counter()-started
    static.record=lambda index:records[index]
    temporal.record=lambda index:records[index]
    indices=[i*static.draws+d for i in selected for d in range(args.draws)]
    # Warm imports/change-of-basis caches before collecting timings.
    for i in indices[:4]:static[i];temporal[i]
    reports={}
    for name,dataset in [('current_only',static),('three_times',temporal)]:
        timers=Timers();elapsed=measure_samples(dataset,indices,timers,name=='three_times')
        report={'samples':len(indices),'seconds':elapsed,'milliseconds_per_sample':1000*elapsed/len(indices),
                'stages':timers.summary()}
        reports[name]=report
        print(name,json.dumps(report),flush=True)
    # Quantify instrumentation overhead on the same samples, without timing wrappers.
    unwrapped={}
    for name,dataset in [('current_only',static),('three_times',temporal)]:
        start=time.perf_counter()
        for index in indices:dataset[index]
        unwrapped[name]={'seconds':time.perf_counter()-start}
        unwrapped[name]['milliseconds_per_sample']=unwrapped[name]['seconds']/len(indices)*1000
    profile=cProfile.Profile();profile.enable()
    for index in indices[:min(128,len(indices))]:temporal[index]
    profile.disable();args.output.mkdir(parents=True,exist_ok=True)
    profile.dump_stats(str(args.output/'temporal_cpu.prof'))
    buffer=io.StringIO();pstats.Stats(profile,stream=buffer).sort_stats('cumulative').print_stats(35)
    (args.output/'temporal_cpu_top.txt').write_text(buffer.getvalue())
    result={'checked_at':dt.datetime.now(dt.timezone.utc).isoformat(),'device':'local CPU','precision':32,
            'torch_threads':torch.get_num_threads(),'cpu':platform.processor(),'python':platform.python_version(),
            'structures':len(selected),'draws_per_structure':args.draws,'sampling_seed':20261218,
            'sampling_epoch':0,'sampling_temperature_K':300,'cache_io':{'seconds':io_seconds,
            'unique_shards':len({r['shard'] for r in loads}),'records':len(records),
            'qualification':'First access in this process; filesystem/page caches were not flushed.'},
            'profiles':reports,'uninstrumented':unwrapped,'records':selected,
            'cache_manifest_sha256':hashlib.sha256((Path(config['data']['cache_dir'])/'manifest.json').read_bytes()).hexdigest(),
            'caution':'CPU cost breakdown excludes batch collation, IPC, GPU computation and parallel overlap; do not read as end-to-end training percentages.'}
    save(args.output/'cpu_report.json',result)
    save(args.output/'cache_io_records.json',loads)
    print('CPU_REPORT',args.output/'cpu_report.json',flush=True)


def historical(args):
    records=[]
    temporal=json.loads((PROJECT/'validation/temporal_gpu_current.json').read_text())
    for run in temporal['runs']:
        path=Path(run['output'])/'pretraining/metrics.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines()[-10:]]
        summaries={}
        for phase in ('train','val'):
            total=sum(row[phase]['seconds'] for row in rows);waiting=sum(row[phase]['data_wait_seconds'] for row in rows)
            summaries[phase]={'epochs':len(rows),'mean_seconds':total/len(rows),'mean_data_wait_seconds':waiting/len(rows),
                               'data_wait_fraction':waiting/total}
        records.append({'kind':'three_times','seed':run['seed'],'last_epoch':rows[-1]['stage_epoch'],
                        'source':str(path),'metrics':summaries})
    old=Path('/mnt/shared-storage-gpfs2/ailab-omnimat-shared/zhangyusu/MP-20/gpu_runs/1000ep-20261215-140339')
    for path in sorted(old.glob('**/metrics.jsonl')):
        if 'pilot' in path.parts:continue
        rows=[json.loads(line) for line in path.read_text().splitlines()[-10:]]
        if not rows:continue
        summaries={}
        for phase in ('train','val'):
            if phase not in rows[-1]:continue
            total=sum(row[phase]['seconds'] for row in rows);waiting=sum(row[phase].get('data_wait_seconds',0.) for row in rows)
            summaries[phase]={'epochs':len(rows),'mean_seconds':total/len(rows),'mean_data_wait_seconds':waiting/len(rows),
                               'data_wait_fraction':waiting/total}
        records.append({'kind':'current_only','source':str(path),'last_epoch':rows[-1].get('epoch'),'metrics':summaries})
    report={'checked_at':dt.datetime.now(dt.timezone.utc).isoformat(),'records':records,
            'qualification':'Existing real-GPU logs: data_wait includes loader work/IPC/startup/I/O, not labels alone. Different model heads and devices preclude attributing the full difference to labels.'}
    save(args.output/'training_wait_report.json',report);print(json.dumps(report,indent=2),flush=True)


class CachedFutureTargets:
    """Frozen-epoch future-label cache; current labels/I/O/IPC stay online."""
    def __init__(self,base,bank_path):
        self.base=base;self.bank_path=bank_path;self.bank=None
    def __len__(self):return len(self.base)
    def __getstate__(self):
        state=self.__dict__.copy();state['bank']=None;return state
    def __getitem__(self,index):
        import torch
        if self.bank is None:self.bank=torch.load(self.bank_path,map_location='cpu',weights_only=True)
        item=self.base[index];saved=self.bank[index]
        if not torch.equal(item.velocities,saved['velocities']):raise ValueError('Frozen label velocity mismatch')
        for name in ['temporal_targets','minimum_distances','future_edge_counts','maximum_displacement']:
            setattr(item,name,saved[name].clone())
        return item


def gpu(args):
    import torch
    from torch.utils.data import DataLoader,Dataset
    import yaml
    from trajcast.pretraining.data import collate_geometry,EdgeBudgetBatchSampler
    from trajcast.pretraining.model import GeometryPretrainingModel
    from trajcast.pretraining.temporal import TemporalGeometryModel,TemporalLoss
    from trajcast.pretraining.train import GeometryLoss
    torch.set_default_dtype(torch.float32);torch.set_num_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('GPU profile requires CUDA')
    config=yaml.safe_load(args.config.read_text());static,temporal=datasets(config)
    opts=config['training'];config['model']['num_chem_elements']=len(static.mapper)
    sampler=EdgeBudgetBatchSampler(temporal,max_edges=opts['max_edges'],max_nodes=opts['max_nodes'],
                                  max_queries=opts['max_queries'],seed=42)
    from itertools import islice
    batch_indices=list(islice(iter(sampler),args.batches+args.warmup))
    wanted=sorted({index for batch in batch_indices for index in batch})
    # Fixed-epoch counterfactual; never reuse these labels at other epochs/velocities.
    bank={};start=time.perf_counter()
    for i in wanted:bank[i]=temporal[i]
    precompute=time.perf_counter()-start
    packed={i:item.clone() for i,item in bank.items()}
    bank_path=args.output/'frozen_future_labels.pt'
    torch.save({i:{name:getattr(item,name).clone() for name in ['velocities','temporal_targets',
                  'minimum_distances','future_edge_counts','maximum_displacement']} for i,item in bank.items()},bank_path)
    cached_future=CachedFutureTargets(static,bank_path)
    # Validate that the cached-label counterfactual changes neither inputs nor targets.
    for i in wanted[:8]:
        item=cached_future[i]
        torch.testing.assert_close(item.geometry_targets,bank[i].geometry_targets,rtol=0,atol=0)
        torch.testing.assert_close(item.temporal_targets,bank[i].temporal_targets,rtol=0,atol=0)
    class Replay(Dataset):
        def __len__(self):return len(temporal)
        def __getitem__(self,i):return packed[i].clone()
    # workers=0 for cached-all isolates ideal zero-label/zero-IPC supply; online
    # paths use the exact production loader options below.
    variants=[('current_only_online',static,False,4),('three_times_online',temporal,True,4),
              ('three_times_cached_future',cached_future,True,4),
              ('three_times_cached_all',Replay(),True,0)]
    results=[]
    for name,dataset,is_temporal,workers in variants:
        torch.manual_seed(42)
        if is_temporal:
            model=TemporalGeometryModel(config['model']).cuda();criterion=TemporalLoss(torch.ones((3,6)),[0.,5.,10.]).cuda()
        else:
            model=GeometryPretrainingModel(config['model']).cuda();criterion=GeometryLoss(torch.ones(6)).cuda()
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=opts['learning_rate'],weight_decay=opts['weight_decay'])
        # Reuse the current static scales from labels in this sample bank.
        scales=torch.stack([item.temporal_targets.square().mean(0) for item in bank.values()]).mean(0).sqrt().clamp_min(1e-8)
        from trajcast.pretraining.geometry import GROUP_SLICES
        grouped=torch.stack([scales[:,b].square().mean(-1).sqrt() for b in GROUP_SLICES],dim=1)
        if is_temporal:criterion.scales.copy_(grouped.cuda())
        else:criterion.scales.copy_(grouped[0].cuda())
        # JIT/Adam warmup from precomputed samples; not included in loader timings.
        def compute(item,update):
            prediction=model(item);loss,groups,n=criterion(prediction,item)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite profiling loss')
            (loss*n).backward()
            if update:
                for parameter in model.parameters():
                    if parameter.grad is not None:parameter.grad.div_(accumulated_centers[0])
                torch.nn.utils.clip_grad_norm_(model.parameters(),opts['max_grad_norm'],error_if_nonfinite=True)
                optimizer.step();optimizer.zero_grad(set_to_none=True)
            return n
        optimizer.zero_grad(set_to_none=True)
        for ids in batch_indices[:args.warmup]:
            item=collate_geometry([bank[i].clone() for i in ids]).cuda()
            from trajcast.pretraining.train import center_weights
            _,valid_centers=center_weights(item);accumulated_centers=[valid_centers]
            compute(item,True)
        torch.cuda.synchronize();optimizer.zero_grad(set_to_none=True)
        options={'multiprocessing_context':'spawn','timeout':180} if workers else {}
        batches=DataLoader(dataset,batch_sampler=batch_indices[args.warmup:],collate_fn=collate_geometry,
                           num_workers=workers,persistent_workers=False,pin_memory=True,**options)
        wall=time.perf_counter();iterator=iter(batches);startup=time.perf_counter()-wall
        events=[];waits=[];collated_graphs=0;accumulated_centers=[0]
        for j in range(args.batches):
            before=time.perf_counter();item=next(iterator);waits.append(time.perf_counter()-before)
            torch.cuda.synchronize();t0=time.perf_counter();item=item.cuda();torch.cuda.synchronize();transfer=time.perf_counter()-t0
            before=time.perf_counter();update=(j+1)%opts['gradient_accumulation']==0 or j+1==args.batches
            # Valid-center weighting matches the production training loop.
            from trajcast.pretraining.train import center_weights
            _,n=center_weights(item);accumulated_centers[0]+=n
            compute(item,update);torch.cuda.synchronize();elapsed=time.perf_counter()-before
            if update:accumulated_centers[0]=0
            events.append({'transfer_seconds':transfer,'gpu_compute_seconds':elapsed,'graphs':item.num_graphs})
            collated_graphs+=item.num_graphs
        total=time.perf_counter()-wall
        result={'variant':name,'workers':workers,'batches':len(events),'structures_with_draws':collated_graphs,
                'seconds':total,'iterator_startup_seconds':startup,'data_wait_seconds':sum(waits),
                'first_batch_wait_seconds':waits[0],'steady_wait_seconds':sum(waits[1:]),
                'transfer_seconds':sum(e['transfer_seconds'] for e in events),
                'gpu_compute_seconds':sum(e['gpu_compute_seconds'] for e in events),
                'structures_per_second':collated_graphs/total,'per_batch':events,'wait_per_batch':waits}
        results.append(result);save(args.output/'gpu_progress.json',{'results':results})
        print(json.dumps({k:v for k,v in result.items() if k not in ['per_batch','wait_per_batch']}),flush=True)
        del iterator,batches,model,criterion,optimizer;torch.cuda.empty_cache()
    report={'finished_at':dt.datetime.now(dt.timezone.utc).isoformat(),'gpu':torch.cuda.get_device_name(0),
            'precompute_seconds':precompute,'bank_samples':len(bank),'sampling_epoch':0,
            'frozen_future_labels_bytes':bank_path.stat().st_size,'results':results,
            'qualification':'Cached-all is an upper bound removing all data preparation and IPC, not a labels-only optimization. Explicit synchronization improves attribution but perturbs overlap. Fixed labels never reused for training.'}
    save(args.output/'gpu_report.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['cpu','historical','gpu']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=PROJECT/'configs/pretrain_mp20.yaml')
    p.add_argument('--structures',type=int,default=384);p.add_argument('--draws',type=int,default=4)
    p.add_argument('--batches',type=int,default=64);p.add_argument('--warmup',type=int,default=4)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    globals()[args.action](args)


if __name__=='__main__':main()
