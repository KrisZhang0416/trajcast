"""Joint three-time geometry/JVP training, separate from the original experiment."""
import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from .geometry import GROUP_NAMES, GROUP_SLICES
from .data import collate_geometry
from .temporal import (TemporalGeometryDataset, TemporalGeometryModel, TemporalLoss,
                       initialize_optimizer, combined, TEMPORAL_VERSION)
from .train import loader, center_weights, atomic_save


@torch.no_grad()
def estimate_temporal_scales(dataset, old_scales, structures):
    sums = torch.zeros((3, 6), dtype=torch.float64)
    count = 0
    minimum = torch.full((3,), float('inf'))
    maximum_displacement = 0.
    near_contacts = torch.zeros(3, dtype=torch.long)
    selected = np.random.default_rng(dataset.seed).permutation(len(dataset.records))[:structures]
    for index in selected:
        data = dataset[int(index)*dataset.draws]
        weight, n = center_weights(data)
        count += n
        for t in range(3):
            for k, b in enumerate(GROUP_SLICES):
                sums[t, k] += (data.temporal_targets[:, t, b].double().square().mean(-1)*weight).sum()
        minimum = torch.minimum(minimum, data.minimum_distances[0])
        near_contacts += (data.minimum_distances[0]<.5).long()
        maximum_displacement = max(maximum_displacement, float(data.maximum_displacement))
    raw = (sums/count).sqrt()
    scales = raw.clamp_min(1e-8).float()
    if old_scales is not None:
        scales[0] = old_scales.float()  # Preserve current normalization only for transfer runs.
    return scales, {'structures':len(selected), 'raw_rms':raw.tolist(), 'scales':scales.tolist(),
                    'minimum_distances_A':minimum.tolist(), 'maximum_displacement_A':maximum_displacement,
                    'structures_with_distance_below_0p5A':near_contacts.tolist()}


def run_epoch(model, criterion, batches, device, optimizer=None, accumulation=4,
              clip=1., max_batches=None, log_every=20):
    training = optimizer is not None
    model.train(training)
    total = np.zeros((3, 6)); baselines = {}; centers = graphs = steps = batches_seen = 0
    accumulated = accumulated_batches = 0
    start = last = time.perf_counter(); waiting = 0.
    minimum = [float('inf')]*3; maximum_displacement = 0.
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    if training:
        optimizer.zero_grad(set_to_none=True)

    def update():
        nonlocal steps, accumulated, accumulated_batches
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(accumulated)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        steps += 1; accumulated = accumulated_batches = 0

    with torch.set_grad_enabled(training):
        for i, data in enumerate(batches):
            if max_batches is not None and i >= max_batches:
                break
            waiting += time.perf_counter()-last
            data = data.to(device)
            predictions = model(data)
            loss, groups, n = criterion(predictions, data)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite temporal loss')
            if training:
                (loss*n).backward(); accumulated += n; accumulated_batches += 1
                if accumulated_batches == accumulation:
                    update()
            else:
                for name, value in criterion.baselines(predictions, data).items():
                    baselines[name] = baselines.get(name, np.zeros(3))+value.cpu().numpy()*n
            total += groups.detach().cpu().numpy()*n
            centers += n; graphs += data.num_graphs; batches_seen += 1
            distances = data.minimum_distances.min(0).values.cpu().tolist()
            minimum = [min(a,b) for a,b in zip(minimum, distances)]
            maximum_displacement = max(maximum_displacement,float(data.maximum_displacement.max()))
            if log_every and (i+1)%log_every == 0:
                print(json.dumps({'phase':'train' if training else 'val','batch':i+1,'loss':float(loss.detach())}),flush=True)
            last = time.perf_counter()
    if training and accumulated:
        update()
    if not centers:
        raise ValueError('No valid temporal batches')
    groups = total/centers
    losses = .2*groups[:, :3].mean(-1)+.8*groups[:, 3:].mean(-1)
    elapsed = time.perf_counter()-start
    return {'loss':float(losses[0]+criterion.future_weight*losses[1:].mean()),
            'time_losses':losses.tolist(), 'groups':groups.tolist(),
            'baselines':{k:(v/centers).tolist() for k,v in baselines.items()},
            'valid_centers':centers, 'structures_with_draws':graphs, 'batches':batches_seen,
            'optimizer_steps':steps, 'seconds':elapsed, 'data_wait_seconds':waiting,
            'structures_per_second':graphs/elapsed, 'minimum_distances_A':minimum,
            'maximum_displacement_A':maximum_displacement,
            'gpu_peak_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    initialization=parser.add_mutually_exclusive_group(required=True)
    initialization.add_argument('--initialize',type=Path)
    initialization.add_argument('--from-scratch',action='store_true')
    parser.add_argument('--initialize-sha256')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--max-train-structures',type=int)
    parser.add_argument('--train-indices',type=Path,help='Pinned training-only MP20 structure indices')
    parser.add_argument('--max-val-structures',type=int)
    parser.add_argument('--max-batches',type=int)
    parser.add_argument('--save-epochs',type=int,nargs='*')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--smoke',action='store_true',help='Allow a source before epoch 500 for implementation checks')
    args=parser.parse_args()
    config=yaml.safe_load(args.config.read_text())
    if args.epochs:config['epochs']=args.epochs
    if args.save_epochs is not None:config['save_epochs']=args.save_epochs
    if config['epochs']<1 or any(x<1 or x>config['epochs'] for x in config['save_epochs']):
        raise ValueError('Invalid epoch count or saving schedule')
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError('Use a new temporal output directory')
    digest=None
    if args.from_scratch:
        base_path=args.config.parent/config.get('base_config','pretrain_mp20.yaml')
        base=yaml.safe_load(base_path.read_text())
        base['training']['seed']=args.seed
        cache_dir=Path(base['data']['cache_dir'])
        manifest=json.loads((cache_dir/'manifest.json').read_text())
        base['model']['num_chem_elements']=len(manifest['atom_type_mapper'])
        source={'next_epoch':0,'run_config':base,'model_config':base['model'],
                'head_config':base.get('head',{}),'atom_type_mapper':manifest['atom_type_mapper'],
                'units':manifest['units'],'scales':None,
                'cache_manifest_sha256':hashlib.sha256((cache_dir/'manifest.json').read_bytes()).hexdigest()}
    else:
        digest=hashlib.sha256(args.initialize.read_bytes()).hexdigest()
        if digest != args.initialize_sha256:
            raise ValueError('Initialization checkpoint SHA-256 mismatch')
        source=torch.load(args.initialize,map_location='cpu',weights_only=True)
        if not args.smoke and source['next_epoch']!=500:
            raise ValueError('Production temporal transfer requires the original epoch-500 checkpoint')
    source_epoch=source['next_epoch']; seed=source['run_config']['training']['seed']
    torch.set_default_dtype(torch.float32);torch.set_num_threads(1);torch.manual_seed(seed)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    times=config['times_fs']; args.output.mkdir(parents=True,exist_ok=True)
    original=deepcopy(source['run_config'])
    original['training']['device']=args.device
    if 'num_workers' in config:original['training']['num_workers']=config['num_workers']
    options=original['training']; cache=Path(original['data']['cache_dir'])
    if hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest()!=source['cache_manifest_sha256']:
        raise ValueError('Source and temporal cache manifests differ')
    common={'cache_dir':cache,'seed':seed,'temperature':original['data']['temperature'],'times':times}
    train_indices=json.loads(args.train_indices.read_text()) if args.train_indices else None
    train=TemporalGeometryDataset(split='train',draws=original['data']['draws_per_epoch'],
                                  structure_indices=train_indices, max_structures=args.max_train_structures,**common)
    val=TemporalGeometryDataset(split='val',draws=original['data'].get('validation_draws',1),
                                max_structures=args.max_val_structures,**common)
    if train.mapper!={int(k):int(v) for k,v in source['atom_type_mapper'].items()}:
        raise ValueError('Source and temporal type maps differ')
    train.set_epoch(source_epoch)
    train_loader,sampler=loader(train,options,True,seed)
    val_loader,_=loader(val,options,False,seed)
    model=TemporalGeometryModel(source['model_config'],source.get('head_config',{}).get('embedding_dim',32),times).to(device)
    if args.from_scratch:
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                    lr=options['learning_rate'],weight_decay=options.get('weight_decay',1e-5))
        if config['warmup_epochs']!=0:
            raise ValueError('Scratch training must not freeze the random current model')
    else:
        model.current.load_state_dict(source['model_state_dict'],strict=True)
        optimizer=initialize_optimizer(model,source,options['learning_rate'])
        for name,value in model.current.state_dict().items():
            if not torch.equal(value.cpu(),source['model_state_dict'][name]):raise ValueError('Source tensor mismatch '+name)
    initial_state_sha256=hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes()
                                                for v in model.state_dict().values())).hexdigest()
    if args.resume:
        checkpoint=torch.load(args.resume,map_location='cpu',weights_only=True)
        if checkpoint['temporal_config']!=config or checkpoint['initialize_sha256']!=digest:
            raise ValueError('Temporal resume configuration/source mismatch')
        if checkpoint.get('seed')!=seed or checkpoint.get('cache_manifest_sha256')!=source['cache_manifest_sha256']:
            raise ValueError('Temporal resume seed/cache mismatch')
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scales=checkpoint['scales']; start=checkpoint['stage_epoch_completed']
        torch.set_rng_state(checkpoint['torch_rng_state'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(checkpoint['cuda_rng_states'])
    else:
        scales,stats=estimate_temporal_scales(train,source['scales'],config.get('normalization_structures',512))
        (args.output/'normalization.json').write_text(json.dumps(stats,indent=2)+'\n');start=0
    criterion=TemporalLoss(scales,times).to(device)
    subset_audit={'train_indices_file':str(args.train_indices) if args.train_indices else None,
                  'train_indices_sha256':hashlib.sha256(args.train_indices.read_bytes()).hexdigest() if args.train_indices else None,
                  'train_structures':len(train.records), 'validation_structures':len(val.records)}
    record={**subset_audit, 'format':TEMPORAL_VERSION,'seed':seed,'temporal_config':config,'source_epoch':source_epoch,
            'initialize':str(args.initialize) if args.initialize else None,'initialize_sha256':digest,'original_config':original,
            'initialization_mode':'random' if args.from_scratch else 'checkpoint',
            'initial_state_sha256':initial_state_sha256,'initial_optimizer_state_count':len(optimizer.state),
            'epoch_numbering':'new temporal stage begins at 1; sampling epoch = source epoch + stage epoch index',
            'time_loss_order':times,'group_order':GROUP_NAMES,'device':str(device),
            'parameter_count':sum(p.numel() for p in model.parameters()),
            'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}}
    (args.output/'run_config.json').write_text(json.dumps(record,indent=2)+'\n')
    # Save reference normalization without writing an extra tensor artifact.
    (args.output/'scales.json').write_text(json.dumps(scales.tolist(),indent=2)+'\n')
    print(json.dumps(record),flush=True)
    with (args.output/'metrics.jsonl').open('a') as stream:
        for epoch in range(start,config['epochs']):
            frozen=epoch<config['warmup_epochs'];model.freeze_current(frozen)
            criterion.future_weight=1. if frozen or config['ramp_epochs']<=1 else .1+.9*min((epoch-config['warmup_epochs'])/(config['ramp_epochs']-1),1.)
            train.set_epoch(source_epoch+epoch);sampler.set_epoch(source_epoch+epoch)
            train_metrics=run_epoch(model,criterion,train_loader,device,optimizer,
                                    options.get('gradient_accumulation',4),options.get('max_grad_norm',1.),
                                    args.max_batches,options.get('log_every',20))
            val_metrics=run_epoch(model,criterion,val_loader,device,max_batches=args.max_batches,log_every=0)
            entry={'stage_epoch':epoch+1,'sampling_epoch':source_epoch+epoch,'current_frozen':frozen,
                   'future_weight':criterion.future_weight,'train':train_metrics,'val':val_metrics}
            stream.write(json.dumps(entry)+'\n');stream.flush();print(json.dumps(entry),flush=True)
            if epoch+1 in config['save_epochs']:
                checkpoint={**subset_audit, 'format':TEMPORAL_VERSION,'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                            'optimizer_state_dict':optimizer.state_dict(),'scales':criterion.scales.cpu().clone(),
                            'stage_epoch_completed':epoch+1,'temporal_config':config,'initialize_sha256':digest,
                            'initialize':str(args.initialize) if args.initialize else None,'source_epoch':source_epoch,'model_config':source['model_config'],
                            'initialization_mode':'random' if args.from_scratch else 'checkpoint',
                            'seed':seed,'cache_manifest_sha256':source['cache_manifest_sha256'],
                            'atom_type_mapper':source['atom_type_mapper'],'units':source['units'],
                            'backbone_state_dict':model.current.backbone_state_dict(),
                            'torch_rng_state':torch.get_rng_state(),
                            'cuda_rng_states':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],'metrics':entry}
                atomic_save(checkpoint,args.output/f'epoch{epoch+1:04d}.pt')


if __name__=='__main__':main()
