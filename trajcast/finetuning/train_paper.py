"""Epoch-based, double-precision quartz training with the paper optimizer."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import torch
import yaml

from .data import MDPairs
from .train import batches,construct_model,evaluate
from .assess import write_json
from trajcast.pretraining.train import atomic_save


def make_optimizer(model,options,mode):
    """Assign every trainable parameter once, with separate MD readout rates."""
    named={name:parameter for name,parameter in model.named_parameters() if parameter.requires_grad}
    groups=[];minimums=[];audit=[]
    if options.get('differential_learning_rates',False):
        if mode!='finetune':raise ValueError('Differential learning rates are reserved for this fine-tuning study')
        head_prefixes=('_int_out.LinearCompression.','_int_out.LinearReadOut.')
        specs=[('backbone',[name for name in named if not name.startswith(head_prefixes)],
                options['backbone_learning_rate'],options['backbone_min_lr']),
               ('md_head',[name for name in named if name.startswith(head_prefixes)],
                options['md_head_learning_rate'],options['md_head_min_lr'])]
    else:
        specs=[('all',list(named),options['learning_rate'],options['scheduler_min_lr'])]
    assigned=[]
    for label,names,rate,minimum in specs:
        if not names or not 0<minimum<=rate:raise ValueError('Invalid optimizer group '+label)
        parameters=[named[name] for name in names];assigned.extend(id(parameter) for parameter in parameters)
        groups.append({'params':parameters,'lr':rate,'name':label});minimums.append(minimum)
        audit.append({'name':label,'initial_learning_rate':rate,'minimum_learning_rate':minimum,
                      'parameter_tensors':len(parameters),'parameter_elements':sum(parameter.numel() for parameter in parameters),
                      'parameter_names':names})
    if len(set(assigned))!=len(assigned) or set(assigned)!={id(value) for value in named.values()}:
        raise ValueError('Optimizer parameter groups overlap or omit parameters')
    optimizer=torch.optim.Adam(groups,lr=options['learning_rate'],amsgrad=True,weight_decay=0.,betas=(.9,.999))
    return optimizer,minimums,audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=['scratch','finetune'],required=True)
    p.add_argument('--fraction',choices=['full','half','y025','y010'],required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--epochs',type=int);p.add_argument('--max-train-batches',type=int)
    p.add_argument('--max-validation-batches',type=int);p.add_argument('--resume',type=Path)
    p.add_argument('--control-file',type=Path,help='Shared epoch-boundary limit/pause control; never interrupts checkpoint writes')
    args=p.parse_args();options=yaml.safe_load(args.config.read_text())
    if args.epochs is not None:options['max_epochs']=args.epochs
    if options['precision']!=64 or options['gradient_accumulation']!=1:
        raise ValueError('Training requires float64 and no accumulation')
    batch_size=options['batch_size']
    if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size<1:
        raise ValueError('batch_size must be a positive integer')
    if batch_size!=2 and options.get('batch_protocol')!='measured-throughput-v1':
        raise ValueError('Non-paper batch size requires the measured-throughput-v1 protocol')
    if options['max_epochs']<1:raise ValueError('Epoch limit must be positive')
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:raise FileExistsError(args.output)
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    plan=json.loads(args.plan.read_text());cache=Path(plan['cache'])
    registry=json.loads(Path(plan['reference']).read_text());manifest=json.loads((cache/'manifest.json').read_text())
    if not manifest['complete'] or manifest.get('precision')!=64 or manifest['timestep_fs']!=30.:
        raise ValueError('Must rebuild float64 graphs directly from raw pairs')
    if registry['atom_type_mapper']!=manifest['atom_type_mapper']:raise ValueError('Mapper mismatch')
    half_file=cache/'train_half_indices.json';half=json.loads(half_file.read_text())
    half_hash=hashlib.sha256(half_file.read_bytes()).hexdigest()
    if half_hash!=plan['half_indices_sha256'] or half_hash!=manifest['half_indices_sha256'] or len(set(half))!=2500:
        raise ValueError('Fixed half subset changed')
    if args.fraction in ('y025','y010'):
        subsets=json.loads(Path(plan['subset_manifest']).read_text())['quartz']['fractions'][args.fraction]
        subset_file=Path(subsets['indices']);rms_file=Path(subsets['rms_file'])
        if hashlib.sha256(subset_file.read_bytes()).hexdigest()!=subsets['indices_sha256'] or hashlib.sha256(rms_file.read_bytes()).hexdigest()!=subsets['rms_sha256']:
            raise ValueError('Pinned fraction indices or training-only RMS changed')
        indices=json.loads(subset_file.read_text())
        if len(indices)!=subsets['count']:raise ValueError('Subset count mismatch')
        train=MDPairs(cache,'train',indices)
    else:
        train=MDPairs(cache,'train',half if args.fraction=='half' else None);rms_file=cache/f'rms_{args.fraction}.json'
    val=MDPairs(cache,'val')
    rms=torch.tensor(json.loads(rms_file.read_text()),dtype=torch.float64)
    config=deepcopy(registry['model_config']);config['precision']=64
    model,audit=construct_model(config,rms,args.seed,args.mode,registry['seeds'][str(args.seed)],registry['atom_type_mapper'])
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    model=model.to(device)
    if any(v.dtype!=torch.float64 for v in model.parameters()):raise ValueError('Model is not float64')
    optimizer,minimums,group_audit=make_optimizer(model,options,args.mode)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=options['scheduler_factor'],
        patience=options['scheduler_patience_epochs'],min_lr=minimums,threshold=0.)
    metadata={'format':'quartz-paper-v1','mode':args.mode,'fraction':args.fraction,'seed':args.seed,
        'model_config':config,'atom_type_mapper':registry['atom_type_mapper'],'rms_targets':rms.tolist(),
        'train_pairs':len(train),'validation_pairs':len(val),'cache':str(cache),
        'cache_manifest_sha256':hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest(),
        'half_indices_sha256':half_hash,'indices':train.indices,'options':options,'audit':audit,
        'initial_optimizer_state_count':len(optimizer.state),'units':manifest['units'],
        'optimizer_parameter_groups':group_audit,
        'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,
        'debug_max_train_batches':args.max_train_batches,'debug_max_validation_batches':args.max_validation_batches,
        'user_control_file':str(args.control_file) if args.control_file else None,
        'protocol_deviations':plan['deviations'],
        'source_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}}
    train_loader,sampler=batches(train,batch_size,args.seed,options['num_workers'],True)
    val_loader,_=batches(val,options.get('validation_batch_size',batch_size),args.seed,options['num_workers'],False)
    start_epoch=0;step=0;best=float('inf');best_epoch=0;bad_epochs=0;order=[]
    if args.resume:
        source=torch.load(args.resume,map_location='cpu',weights_only=True)
        for key in ['mode','fraction','seed','cache_manifest_sha256','half_indices_sha256','model_config',
                    'debug_max_train_batches','debug_max_validation_batches']:
            if metadata[key]!=source['metadata'][key]:raise ValueError('Resume mismatch '+key)
        previous_options=source['metadata']['options'].copy();current_options=options.copy()
        previous_options.pop('max_epochs');current_options.pop('max_epochs')
        if previous_options!=current_options:raise ValueError('Resume optimizer/protocol mismatch')
        model.load_state_dict(source['model_state_dict'],strict=True)
        optimizer.load_state_dict(source['optimizer_state_dict']);scheduler.load_state_dict(source['scheduler_state_dict'])
        start_epoch=source['completed_epochs'];step=source['step'];best=source['best_val_loss']
        best_epoch=source['best_epoch'];bad_epochs=source['bad_epochs']
        order=source.get('first_batches',[])
        if not order and (args.resume.parent/'first_batches.json').exists():
            order=json.loads((args.resume.parent/'first_batches.json').read_text())[:min(step,4)]
        if step<4 and len(order)!=step:raise ValueError('Partial pilot lacks original batch-order audit; restart this pilot')
        torch.set_rng_state(source['torch_rng_state'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(source['cuda_rng_states'])
    write_json(args.output/'run_config.json',metadata);write_json(args.output/'train_indices.json',train.indices)
    def save(name,epoch):
        atomic_save({'format':'quartz-paper-v1','model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
            'model_config':config,'atom_type_mapper':registry['atom_type_mapper'],'rms_targets':rms,
            'metadata':metadata,'step':step,'completed_epochs':epoch,'best_val_loss':best,'best_epoch':best_epoch,
            'first_batches':order,
            'bad_epochs':bad_epochs,'optimizer_state_dict':optimizer.state_dict(),'scheduler_state_dict':scheduler.state_dict(),
            'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':torch.cuda.get_rng_state_all() if device.type=='cuda' else []},args.output/name)
    started=time.perf_counter();completed=start_epoch;stop_reason='max_epochs'
    def requested_control():
        control=json.loads(args.control_file.read_text()) if args.control_file and args.control_file.exists() else {}
        cap=control.get('max_epochs',options['max_epochs'])
        if isinstance(cap,bool) or not isinstance(cap,int) or not 1<=cap<=options['max_epochs']:
            raise ValueError('Control epoch limit must be a positive integer within the configured budget')
        return cap,bool(control.get('pause_after_epoch',False))
    with (args.output/'metrics.jsonl').open('a') as metrics:
        if not args.resume:
            initial=evaluate(model,val_loader,device,args.max_validation_batches)
            best=initial['normalized_mse'];save('best.pt',0)
            metrics.write(json.dumps({'epoch':0,'step':0,'val':initial,'initial':True})+'\n');metrics.flush()
        for epoch in range(start_epoch,options['max_epochs']):
            cap,pause=requested_control()
            if completed>=cap or pause:
                stop_reason='user_requested_pause' if pause else ('max_epochs' if cap==options['max_epochs'] else 'user_epoch_limit')
                break
            model.train();sampler.set_epoch(epoch);squared=0.;components=0;epoch_start=time.perf_counter()
            for i,data in enumerate(train_loader):
                if args.max_train_batches is not None and i>=args.max_train_batches:break
                data=data.to(device)
                if data.pos.dtype!=torch.float64:raise ValueError('Input precision lost')
                if step<4:order.append(data.frame_id.cpu().tolist())
                target=torch.cat((data.displacements,data.update_velocities),-1)/model.rms_targets.repeat_interleave(3)
                optimizer.zero_grad(set_to_none=True);prediction=model(data).target
                loss=(prediction-target).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite supervised loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),options['max_grad_norm'],error_if_nonfinite=True)
                optimizer.step();step+=1;squared+=float(loss.detach())*target.numel();components+=target.numel()
                if step<=4:write_json(args.output/'first_batches.json',order)
                if step%options['log_interval_steps']==0:
                    print(json.dumps({'epoch':epoch+1,'step':step,'batch_in_epoch':i+1,
                        'train_normalized_mse':squared/components,'seconds_per_update':(time.perf_counter()-epoch_start)/(i+1)}),flush=True)
            if not components:raise ValueError('Empty training epoch')
            validation=evaluate(model,val_loader,device,args.max_validation_batches)
            improved=validation['normalized_mse']<best
            if improved:best=validation['normalized_mse'];best_epoch=epoch+1;bad_epochs=0
            else:bad_epochs+=1
            scheduler.step(validation['normalized_mse']);completed=epoch+1
            entry={'epoch':completed,'step':step,'train_normalized_mse':squared/components,'val':validation,
                'best_val_loss':best,'best_epoch':best_epoch,'bad_epochs':bad_epochs,
                'learning_rate':optimizer.param_groups[0]['lr'],'epoch_seconds':time.perf_counter()-epoch_start,
                'learning_rates':{group.get('name',f'group{index}'):group['lr'] for index,group in enumerate(optimizer.param_groups)},
                'elapsed_seconds':time.perf_counter()-started}
            metrics.write(json.dumps(entry)+'\n');metrics.flush();print(json.dumps(entry),flush=True)
            if improved:save('best.pt',completed)
            save('latest.pt',completed)
            if completed%options['checkpoint_every_epochs']==0:save(f'epoch{completed:04d}.pt',completed)
            write_json(args.output/'progress.json',entry)
            if options.get('early_stopping_enabled',False) and bad_epochs>=options['early_stopping_patience_epochs']:
                stop_reason='validation_early_stopping';break
        if step<4:write_json(args.output/'first_batches.json',order)
        save('final.pt',completed)
    write_json(args.output/'training_complete.json',{'completed_epochs':completed,'steps':step,'best_epoch':best_epoch,
        'best_val_loss':best,'seconds':time.perf_counter()-started,'stop_reason':stop_reason,
        'scientific_result':args.max_train_batches is None and args.max_validation_batches is None})


if __name__=='__main__':main()
