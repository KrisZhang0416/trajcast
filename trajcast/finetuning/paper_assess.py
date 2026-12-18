"""Paper-length quartz forecasts, temperature diagnostics and species VDOS.

No reference MD spectrum or potential-energy claim is inferred from shuffled
pairs. The released IBM model can instead be used as a labelled implementation
control. Velocities are retained at EVERY forecast step, avoiding aliasing from
the less frequent position snapshots.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from .assess import write_json
from .data import MDPairs
from .train import batches,evaluate
from trajcast.model.models import EfficientTrajCastModel
from trajcast.model.forecast_tools import Temperature,CSVRThermostat
from trajcast.pretraining.data import collate_geometry
from trajcast.utils.misc import GLOBAL_DEVICE


class ChunkedVelocities:
    """Bounded reads on GPFS/FUSE, which may not support memory mapping."""
    def __init__(self,root):
        self.root=Path(root);self.manifest=json.loads((self.root/'velocities_manifest.json').read_text())
        self.shape=tuple(self.manifest['shape']);self.cache=OrderedDict()
    def __len__(self):return self.shape[0]
    def __getitem__(self,index):
        if not isinstance(index,slice) or index.step not in (None,1):raise TypeError('Contiguous slices required')
        start,stop,_=index.indices(len(self));parts=[]
        for chunk in self.manifest['chunks']:
            if chunk['stop']<=start or chunk['start']>=stop:continue
            name=chunk['file']
            if name not in self.cache:
                self.cache[name]=np.load(self.root/name)
                if len(self.cache)>12:self.cache.popitem(last=False)
            self.cache.move_to_end(name)
            parts.append(self.cache[name][max(start,chunk['start'])-chunk['start']:min(stop,chunk['stop'])-chunk['start']])
        return np.concatenate(parts,axis=0) if parts else np.empty((0,*self.shape[1:]),dtype=np.float64)


def spectrum(velocities,z,dt_fs,path):
    """Welch velocity spectrum (species normalized), read in bounded windows."""
    count=len(velocities);length=min(8192,count)
    if length<32:return {'available':False,'reason':'fewer than32 production frames'}
    window=np.hanning(length);frequency=np.fft.rfftfreq(length,dt_fs*1e-15)/29979245800.
    values={};step=max(1,length//2)
    for number,label in [(8,'O'),(14,'Si')]:
        mask=z==number;sum_power=np.zeros(len(frequency));windows=0
        for start in range(0,count-length+1,step):
            part=np.asarray(velocities[start:start+length])[:,mask,:].copy()
            part-=part.mean(axis=0,keepdims=True);part*=window[:,None,None]
            transform=np.fft.rfft(part,axis=0);sum_power+=(np.abs(transform)**2).sum((1,2));windows+=1
        power=sum_power/max(windows,1)
        # NumPy 2.4 removed np.trapz. Use the trapezoidal formula directly;
        # these array operations work in both the CPU and GPU environments.
        integral=np.sum(.5*(power[1:]+power[:-1])*np.diff(frequency))
        if not np.isfinite(integral) or integral<=0:raise ValueError('Invalid velocity spectrum')
        values[label]=power/integral
    np.savez_compressed(path,frequency_cm_inverse=frequency,**values)
    return {'available':True,'frames':count,'frame_interval_fs':dt_fs,'welch_window_frames':length,
            'frequency_resolution_cm_inverse':float(frequency[1]-frequency[0]),
            'nyquist_cm_inverse':float(frequency[-1]),'normalization':'unit integral per species',
            'reference':'No continuous MD reference is present in the released paired dataset.'}


def load_model(path,device,official_config=None):
    torch.set_default_dtype(torch.float64)
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    if official_config:
        config=yaml.safe_load(Path(official_config).read_text())['model']
        model=EfficientTrajCastModel(config=config)
        model.load_state_dict(checkpoint,strict=True)
        # Official readout normalization lives in state buffers. The vanilla
        # constructor's Python scalar dictionaries must use the loaded values.
        for i,field in enumerate(['displacements','update_velocities']):
            model._encoding.Normalization.stds[field]=model.rms_targets[i]
            model._encoding.Normalization.means[field]=model.mean_targets[i]
        metadata={'kind':'official_IBM_implementation_control','checkpoint':str(path)}
    else:
        config=checkpoint['model_config']
        model=EfficientTrajCastModel(config=config,rms_targets=checkpoint['rms_targets'].tolist())
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        metadata={'kind':'retrained_comparison','selected_epoch':checkpoint['completed_epochs'],
                  'selected_step':checkpoint['step'],'training_metadata':checkpoint['metadata']}
    metadata['checkpoint_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    model=model.to(device).eval()
    return model,metadata


@torch.no_grad()
def trajectory(model,record,options,device,output,replica):
    output.mkdir(parents=True,exist_ok=True)
    data=collate_geometry([record]).to(device)
    for key in ['displacements','update_velocities']:del data[key]
    cell=data.cell[0];inverse=torch.linalg.inv(cell);data.pos=(data.pos@inverse).remainder(1.)@cell
    data.cutoff_radius=float(model.edge_cutoff)
    temperature=Temperature('real',data.num_nodes,3).to(device)
    seed=options['rollout_seed']+replica;torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    # Maxwell-Boltzmann velocities with zero COM motion, paired across models.
    data.velocities=torch.randn_like(data.pos)*torch.sqrt(8.314462618e-7*options['rollout_temperature_K']/data.atomic_masses)
    data.velocities-=(data.atomic_masses*data.velocities).sum(0)/data.total_mass[0]
    data.velocities*=np.sqrt(options['rollout_temperature_K']/temperature(data))
    initial_velocity_hash=hashlib.sha256(data.velocities.cpu().numpy().tobytes()).hexdigest()
    dt=options['rollout_timestep_fs'];equil=options['rollout_equilibration_steps'];production=options['rollout_production_steps']
    thermostat=CSVRThermostat(options['rollout_temperature_K'],dt,options['rollout_thermostat_damping_fs'],temperature,equil+production).to(device)
    z=data.atomic_numbers.reshape(-1).cpu().numpy();np.savez(output/'system.npz',cell=cell.cpu().numpy(),atomic_numbers=z)
    started=time.perf_counter();history=[];reached=0;status='completed';reason=None;production_count=0
    buffer=[];position_buffer=[];buffer_start=0;position_count=0;position_written=0
    velocity_chunks=[];position_chunks=[]
    (output/'velocity_chunks').mkdir(exist_ok=True);(output/'position_chunks').mkdir(exist_ok=True)
    scale=model.rms_targets.repeat_interleave(3)
    def flush():
        nonlocal buffer_start,position_written
        if buffer:
            block=torch.stack(buffer).cpu().numpy();name=f'velocity_chunks/frames-{buffer_start:07d}.npy'
            np.save(output/name,block);velocity_chunks.append({'file':name,'start':buffer_start,'stop':buffer_start+len(block)})
            buffer_start+=len(block);buffer.clear()
            write_json(output/'velocities_manifest.json',{'dtype':'float64','shape':[buffer_start,data.num_nodes,3],
                'target_frames':production,'frame_interval_fs':dt,'chunks':velocity_chunks})
        if position_buffer:
            block=torch.stack(position_buffer).cpu().numpy();name=f'position_chunks/frames-{position_written:07d}.npy'
            np.save(output/name,block);position_chunks.append({'file':name,'start':position_written,'stop':position_written+len(block)})
            position_written+=len(block);position_buffer.clear()
            write_json(output/'positions_manifest.json',{'dtype':'float64','shape':[position_written,data.num_nodes,3],
                'first_production_frame_index':0,'production_frame_stride':options['rollout_positions_save_every'],
                'frame_interval_fs':dt*options['rollout_positions_save_every'],'chunks':position_chunks})
    for step in range(1,equil+production+1):
        data.update_edge_index()
        if not data.num_edges:status='unstable';reason='empty_graph';break
        distance=(data.pos[data.edge_index[1]]-data.pos[data.edge_index[0]]+data.shifts).norm(dim=-1)
        minimum=float(distance.min())
        if minimum<options['minimum_distance_A']:status='unstable';reason='atomic_overlap';break
        prediction=model(data).target*scale
        if not torch.isfinite(prediction).all():status='unstable';reason='nonfinite_prediction';break
        displacement=float(prediction[:,:3].norm(dim=-1).max());data.velocities=prediction[:,3:].clone()
        pre_temperature=temperature(data)
        if displacement>options['maximum_step_displacement_A']:status='unstable';reason='large_step_displacement';break
        if not .1*options['rollout_temperature_K']<=pre_temperature<=10*options['rollout_temperature_K']:
            status='unstable';reason='prethermostat_temperature';break
        data.pos=((data.pos+prediction[:,:3])@inverse).remainder(1.)@cell
        data=thermostat(data,step);reached=step
        if not torch.isfinite(data.velocities).all():status='unstable';reason='nonfinite_thermostat';break
        post_temperature=temperature(data)
        if step%10==0:history.append([step,pre_temperature,post_temperature,minimum,displacement])
        if step>equil:
            buffer.append(data.velocities.detach().clone());production_count+=1
            if (production_count-1)%options['rollout_positions_save_every']==0:
                position_buffer.append(data.pos.detach().clone());position_count+=1
            if len(buffer)>=1000:flush()
        if step%1000==0 or step in [options['rollout_gate_steps'],equil,equil+production]:
            info={'step':step,'time_ps':step*dt/1000,'production_frames':production_count,
                  'production_time_ps':production_count*dt/1000,'temperature_K':post_temperature,
                  'seconds':time.perf_counter()-started}
            write_json(output/'progress.json',info);print(json.dumps({'replica':replica,**info}),flush=True)
    flush()
    if status=='completed':
        data.update_edge_index()
        final_distances=(data.pos[data.edge_index[1]]-data.pos[data.edge_index[0]]+data.shifts).norm(dim=-1)
        if not len(final_distances) or float(final_distances.min())<options['minimum_distance_A']:
            status='unstable';reason='final_atomic_overlap'
    np.save(output/'thermodynamics.npy',np.array(history).reshape(-1,5))
    spectral=spectrum(ChunkedVelocities(output),z,dt,output/'vdos.npz') if production_count else {'available':False,'reason':'failed before production'}
    if history:
        array=np.array(history);sample=array[array[:,0]>equil]
        temperatures={'production_samples':len(sample),'mean_K':float(sample[:,2].mean()) if len(sample) else None,
                      'std_K':float(sample[:,2].std()) if len(sample) else None,
                      'canonical_expected_std_K':float(options['rollout_temperature_K']*np.sqrt(2/(3*data.num_nodes-3)))}
    else:temperatures={}
    result={'status':status,'reason':reason,'steps':reached,'total_time_ps':reached*dt/1000,
        'production_frames':production_count,'position_frames':position_count,'production_time_ps':production_count*dt/1000,
        'equilibration_steps':equil,'target_production_steps':production,'initial_test_index':int(record.frame_id[0]),
        'initial_velocity_sha256':initial_velocity_hash,'random_seed':seed,'temperature':temperatures,'vdos':spectral,
        'seconds':time.perf_counter()-started,'energy_distribution':{'available':False,'reason':
            'Exact original truncated-BKS input parameters and continuous MD reference are not released with paired data.'}}
    write_json(output/'summary.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--official-config',type=Path);p.add_argument('--device',default='cuda')
    p.add_argument('--max-test-batches',type=int);p.add_argument('--production-steps',type=int)
    p.add_argument('--equilibration-steps',type=int);p.add_argument('--replicas',type=int)
    args=p.parse_args();torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    device=torch.device(args.device);GLOBAL_DEVICE.device=device
    plan=json.loads(args.plan.read_text());cache=Path(plan['cache']);options=yaml.safe_load(args.config.read_text())
    for key,value in [('rollout_production_steps',args.production_steps),('rollout_equilibration_steps',args.equilibration_steps),('rollout_replicas',args.replicas)]:
        if value is not None:options[key]=value
    if options['rollout_production_steps']<1 or options['rollout_equilibration_steps']<0:raise ValueError('Invalid duration')
    manifest=json.loads((cache/'manifest.json').read_text());audit=manifest['audit']['train']
    options['minimum_distance_A']=.5*audit['minimum_distance_A']['min']
    options['maximum_step_displacement_A']=max(1.,10*audit['max_displacement_A']['max'])
    model,metadata=load_model(args.checkpoint,device,args.official_config)
    if not args.official_config and metadata['training_metadata']['cache_manifest_sha256']!=hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest():
        raise ValueError('Assessment cache changed')
    test=MDPairs(cache,'test');args.output.mkdir(parents=True,exist_ok=True)
    # Official mapper is O:0, Si:1, unlike MP20's 88-element mapper.
    if args.official_config:
        # Use a module-level subclass so mapping also applies to future batched loading.
        test=OfficialPairs(cache,'test')
    loader,_=batches(test,2,0,0,False);errors=evaluate(model,loader,device,args.max_test_batches)
    errors.update({'test_pairs':len(test),'partial_test':args.max_test_batches is not None,'model':metadata})
    write_json(args.output/'test_errors.json',errors);write_json(args.output/'protocol.json',options)
    indices=np.random.default_rng(options['rollout_seed']).choice(len(test),options['rollout_replicas'],replace=False).tolist()
    results=[]
    for replica,index in enumerate(indices):
        folder=args.output/f'rollout_{replica:02d}'
        if (folder/'summary.json').exists():result=json.loads((folder/'summary.json').read_text())
        else:result=trajectory(model,test[index],options,device,folder,replica)
        results.append(result)
    write_json(args.output/'assessment_complete.json',{'test_errors':errors,'rollouts':results,
        'completed':sum(r['status']=='completed' for r in results),'total':len(results),
        'reference_MD_available':False,'official_control':bool(args.official_config)})


class OfficialPairs(MDPairs):
    def __getitem__(self,index):
        data=super().__getitem__(index)
        data.atom_types=torch.where(data.atomic_numbers==8,0,1)
        distance=(data.pos[data.edge_index[1]]-data.pos[data.edge_index[0]]+data.shifts).norm(dim=-1)
        keep=distance<4.5;data.edge_index=data.edge_index[:,keep];data.shifts=data.shifts[keep]
        return data


if __name__=='__main__':main()
