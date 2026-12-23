"""Matched quartz fine-tuning/random-init training with fixed update budgets."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
import yaml

from .data import MDPairs
from trajcast.model.models import EfficientTrajCastModel
from trajcast.pretraining.data import EdgeBudgetBatchSampler, collate_geometry
from trajcast.pretraining.model import load_pretrained_backbone
from trajcast.pretraining.train import atomic_save


def batches(dataset,batch_size,seed,workers=0,shuffle=False):
    sampler=EdgeBudgetBatchSampler(dataset,max_edges=100000000,max_nodes=162*batch_size,
                                    max_queries=1,shuffle=shuffle,seed=seed)
    options={'multiprocessing_context':'spawn','timeout':180} if workers else {}
    result=DataLoader(dataset,batch_sampler=sampler,collate_fn=collate_geometry,
                       num_workers=workers,persistent_workers=bool(workers),
                       generator=torch.Generator().manual_seed(seed),**options)
    return result,sampler


@torch.no_grad()
def evaluate(model,loader,device,max_batches=None):
    model.eval();scale=model.rms_targets.repeat_interleave(3)
    squared=0.;components=0;absolute=torch.zeros(2,dtype=torch.float64)
    ballistic=torch.zeros(2,dtype=torch.float64);element={}
    started=time.perf_counter()
    for i,data in enumerate(loader):
        if max_batches is not None and i>=max_batches:break
        data=data.to(device)
        target=torch.cat((data.displacements,data.update_velocities),-1)
        naive=torch.cat((data.velocities*30.,data.velocities),-1)
        output=model(data).target
        err=output*scale-target
        squared+=float((err/scale).square().sum());components+=err.numel()
        absolute+=err.abs().reshape(-1,2,3).sum((0,2)).cpu().double()
        ballistic+=(naive-target).abs().reshape(-1,2,3).sum((0,2)).cpu().double()
        for z in [8,14]:
            mask=data.atomic_numbers.reshape(-1)==z
            group=element.setdefault(str(z),{'sums':torch.zeros(2,dtype=torch.float64),'count':0})
            group['sums']+=err[mask].abs().reshape(-1,2,3).sum((0,2)).cpu().double()
            group['count']+=int(mask.sum())*3
    if not components:raise ValueError('No evaluation pairs')
    return {'normalized_mse':squared/components,'displacement_mae_A':float(absolute[0]/(components/2)),
            'velocity_mae_A_per_fs':float(absolute[1]/(components/2)),
            'ballistic_displacement_mae_A':float(ballistic[0]/(components/2)),
            'ballistic_velocity_mae_A_per_fs':float(ballistic[1]/(components/2)),
            'by_atomic_number':{z:{'displacement_mae_A':float(g['sums'][0]/g['count']),
                                   'velocity_mae_A_per_fs':float(g['sums'][1]/g['count'])} for z,g in element.items()},
            'atomic_components':components,'seconds':time.perf_counter()-started}


def construct_model(config,rms,seed,mode,reference,atom_type_mapper):
    torch.manual_seed(seed)
    model=EfficientTrajCastModel(config=deepcopy(config),rms_targets=rms.tolist())
    head_names=[k for k in model.state_dict() if k.startswith(('_int_out.LinearCompression.','_int_out.LinearReadOut.'))]
    head_hash=hashlib.sha256(b''.join(model.state_dict()[k].numpy().tobytes() for k in head_names)).hexdigest()
    audit={'mode':mode,'md_readout_initial_sha256':head_hash,'source_checkpoint':None}
    if mode=='finetune':
        path=Path(reference['checkpoint']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=reference['sha256']:raise ValueError('Pre-training checkpoint hash mismatch')
        source=torch.load(path,map_location='cpu',weights_only=True)
        expected_epoch=reference.get('epoch',500)
        actual_epoch=source.get('next_epoch',source.get('stage_epoch_completed'))
        actual_seed=source.get('seed',source.get('run_config',{}).get('training',{}).get('seed'))
        times=source.get('temporal_config',{}).get('times_fs',[0.])
        actual_tau=len(times)-1
        if actual_epoch!=expected_epoch or actual_seed!=seed:
            raise ValueError('Unexpected pre-training epoch/seed')
        if 'tau' in reference and actual_tau!=reference['tau']:
            raise ValueError('Unexpected pre-training time supervision')
        audit.update(load_pretrained_backbone(model,source,atom_type_mapper))
        audit.update({'source_checkpoint':str(path),'source_sha256':digest,'source_epoch':actual_epoch,
                      'source_tau':actual_tau,'source_times_fs':times,'source_format':source.get('format')})
    return model,audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--references',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',choices=['scratch','finetune'],required=True)
    p.add_argument('--fraction',choices=['full','half'],required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int);p.add_argument('--validation-interval',type=int)
    p.add_argument('--max-validation-batches',type=int);p.add_argument('--resume',type=Path)
    args=p.parse_args();torch.set_default_dtype(torch.float32);torch.set_num_threads(1)
    options=yaml.safe_load(args.config.read_text())
    if args.steps is not None:options['optimizer_steps']=args.steps
    if args.validation_interval is not None:options['validation_interval']=args.validation_interval
    if min(options['optimizer_steps'],options['validation_interval'])<1:raise ValueError('Invalid budget')
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:raise FileExistsError(args.output)
    args.output.mkdir(parents=True,exist_ok=True)
    reference=json.loads(args.references.read_text());manifest=json.loads((args.cache/'manifest.json').read_text())
    if not manifest['complete'] or manifest['timestep_fs']!=30.:raise ValueError('Invalid MD cache')
    if manifest['atom_type_mapper']!=reference['atom_type_mapper']:raise ValueError('Element mapping mismatch')
    half=json.loads((args.cache/'train_half_indices.json').read_text())
    half_hash=hashlib.sha256((args.cache/'train_half_indices.json').read_bytes()).hexdigest()
    if half_hash!=manifest['half_indices_sha256'] or len(set(half))!=2500:raise ValueError('Half subset hash/count mismatch')
    train=MDPairs(args.cache,'train',half if args.fraction=='half' else None)
    val=MDPairs(args.cache,'val')
    rms=torch.tensor(json.loads((args.cache/f'rms_{args.fraction}.json').read_text()))
    model,audit=construct_model(reference['model_config'],rms,args.seed,args.mode,reference['seeds'][str(args.seed)],reference['atom_type_mapper'])
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    model=model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=options['learning_rate'],weight_decay=options['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=4,min_lr=1e-6)
    metadata={'format':'quartz-md-v1','mode':args.mode,'fraction':args.fraction,'seed':args.seed,
              'model_config':reference['model_config'],'atom_type_mapper':reference['atom_type_mapper'],
              'rms_targets':rms.tolist(),'train_pairs':len(train),'validation_pairs':len(val),
              'cache':str(args.cache),'cache_manifest_sha256':hashlib.sha256((args.cache/'manifest.json').read_bytes()).hexdigest(),
              'half_indices_sha256':half_hash,'indices':train.indices,'options':options,'audit':audit,
              'initial_optimizer_state_count':len(optimizer.state),'units':manifest['units'],
              'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,
              'source_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}}
    (args.output/'run_config.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (args.output/'train_indices.json').write_text(json.dumps(train.indices)+'\n')
    train_loader,sampler=batches(train,options['batch_size'],args.seed,options['num_workers'],True)
    val_loader,_=batches(val,options['batch_size'],args.seed,options['num_workers'],False)
    epoch=0;batch_in_epoch=0;step=0;best=float('inf');iterator=None
    if args.resume:
        checkpoint=torch.load(args.resume,map_location='cpu',weights_only=True)
        for key in ['mode','fraction','seed','cache_manifest_sha256','half_indices_sha256','options']:
            if metadata[key]!=checkpoint['metadata'][key]:raise ValueError('Resume mismatch '+key)
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict']);scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        step=checkpoint['step'];best=checkpoint['best_val_loss'];epoch=checkpoint['stream_epoch'];batch_in_epoch=checkpoint['batch_in_epoch']
        torch.set_rng_state(checkpoint['torch_rng_state'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(checkpoint['cuda_rng_states'])

    def save(name,current_step):
        atomic_save({'format':'quartz-md-v1','model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                     'model_config':reference['model_config'],'atom_type_mapper':reference['atom_type_mapper'],
                     'rms_targets':rms,'optimizer_state_dict':optimizer.state_dict(),'scheduler_state_dict':scheduler.state_dict(),
                     'step':current_step,'best_val_loss':best,'stream_epoch':epoch,'batch_in_epoch':batch_in_epoch,
                     'metadata':metadata,'torch_rng_state':torch.get_rng_state(),
                     'cuda_rng_states':torch.cuda.get_rng_state_all() if device.type=='cuda' else []},args.output/name)

    sampler.set_epoch(epoch);iterator=iter(train_loader)
    for _ in range(batch_in_epoch):next(iterator)
    def next_batch():
        nonlocal iterator,epoch,batch_in_epoch
        try:data=next(iterator)
        except StopIteration:
            epoch+=1;batch_in_epoch=0;sampler.set_epoch(epoch);iterator=iter(train_loader);data=next(iterator)
        batch_in_epoch+=1
        return data

    with (args.output/'metrics.jsonl').open('a') as metrics:
        if not args.resume:
            initial=evaluate(model,val_loader,device,args.max_validation_batches)
            best=initial['normalized_mse'];save('best.pt',0)
            metrics.write(json.dumps({'step':0,'val':initial,'initial':True})+'\n');metrics.flush()
        window_loss=0.;window_count=0;window_start=time.perf_counter();started=window_start
        order=[]
        for step in range(step+1,options['optimizer_steps']+1):
            model.train();optimizer.zero_grad(set_to_none=True);count=0
            for _ in range(options['gradient_accumulation']):
                data=next_batch().to(device)
                if step<=4:order.append(data.frame_id.cpu().tolist())
                raw=torch.cat((data.displacements,data.update_velocities),-1)
                prediction=model(data).target
                target=raw/model.rms_targets.repeat_interleave(3)
                loss=(prediction-target).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite MD loss')
                (loss*data.num_nodes).backward();count+=data.num_nodes
                window_loss+=float(loss.detach())*data.num_nodes;window_count+=data.num_nodes
            for parameter in model.parameters():
                if parameter.grad is not None:parameter.grad.div_(count)
            torch.nn.utils.clip_grad_norm_(model.parameters(),options['max_grad_norm'],error_if_nonfinite=True)
            optimizer.step()
            if step==4 or step==options['optimizer_steps'] and step<4:
                (args.output/'first_batches.json').write_text(json.dumps(order)+'\n')
            if step%options['log_interval']==0:
                print(json.dumps({'step':step,'train_normalized_mse':window_loss/window_count,
                                  'seconds_per_update':(time.perf_counter()-window_start)/min(step,options['log_interval'])}),flush=True)
                window_loss=0.;window_count=0;window_start=time.perf_counter()
            if step%options['validation_interval']==0 or step==options['optimizer_steps']:
                validation=evaluate(model,val_loader,device,args.max_validation_batches)
                improved=validation['normalized_mse']<best;best=min(best,validation['normalized_mse'])
                scheduler.step(validation['normalized_mse'])
                entry={'step':step,'val':validation,'best_val_loss':best,'learning_rate':optimizer.param_groups[0]['lr'],
                       'elapsed_seconds':time.perf_counter()-started,'completed_data_passes':epoch}
                metrics.write(json.dumps(entry)+'\n');metrics.flush();print(json.dumps(entry),flush=True)
                if improved:save('best.pt',step)
                save('latest.pt',step)
        save('final.pt',step)
    (args.output/'training_complete.json').write_text(json.dumps({'steps':step,'best_val_loss':best,
                                                                'seconds':time.perf_counter()-started},indent=2)+'\n')


if __name__=='__main__':main()
