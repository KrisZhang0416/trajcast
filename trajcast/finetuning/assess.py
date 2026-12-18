"""Held-out one-step errors and paired, thermostatted quartz rollouts.

The released shuffled pairs support ensemble structural references, not a
reference VACF, VDOS, or energy-drift claim.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from ase.neighborlist import primitive_neighbor_list
import torch
import yaml

from .data import MDPairs
from .train import batches, evaluate
from trajcast.model.models import EfficientTrajCastModel
from trajcast.model.forecast_tools import CSVRThermostat, Temperature
from trajcast.pretraining.data import collate_geometry
from trajcast.utils.misc import GLOBAL_DEVICE


def write_json(path,value):
    path=Path(path);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def structure(pos,cell,z):
    """All periodic images, directed pair RDF, nearest-neighbor angles."""
    i,j,s=primitive_neighbor_list('ijS',[True]*3,cell,pos,5.,self_interaction=False)
    vectors=pos[j]-pos[i]+s@cell;distance=np.linalg.norm(vectors,axis=1)
    bins=np.linspace(0,5,101);shell=4*np.pi/3*np.diff(bins**3);volume=abs(np.linalg.det(cell))
    result={};counts={}
    for a,b,label in [(14,14,'Si-Si'),(14,8,'Si-O'),(8,8,'O-O')]:
        hist=np.histogram(distance[(z[i]==a)&(z[j]==b)],bins)[0]
        result[label]=hist/(np.sum(z==a)*(np.sum(z==b)-(a==b))/volume*shell)
    for center,neighbor,n,label in [(14,8,4,'O-Si-O'),(8,14,2,'Si-O-Si')]:
        angles=[];missing=0
        for atom in np.flatnonzero(z==center):
            edges=np.flatnonzero((i==atom)&(z[j]==neighbor)&(distance<2.5))
            if len(edges)<n:missing+=1;continue
            edges=edges[np.argsort(distance[edges])[:n]]
            unit=vectors[edges]/distance[edges,None]
            dots=unit@unit.T
            angles.extend(np.rad2deg(np.arccos(np.clip(dots[np.triu_indices(n,1)],-1,1))).tolist())
        hist=np.histogram(angles,np.linspace(0,180,91))[0].astype(float)
        result[label]=hist/max(hist.sum(),1)/2.
        counts[label]={'centers':int(np.sum(z==center)),'missing_neighbors':missing}
    return result,counts


def average_structures(items):
    return {key:np.mean([item[key] for item in items],axis=0).tolist() for key in items[0]} if items else {}


def make_protocol(cache,options):
    manifest=json.loads((cache/'manifest.json').read_text());audit=manifest['audit']['train']
    indices=np.random.default_rng(options['rollout_seed']).choice(len(manifest['splits']['test']),
                                                               options['rollout_initial_states'],replace=False).tolist()
    return {'test_indices':indices,'random_seed':options['rollout_seed'],'timestep_fs':30.,
            'target_temperature_K':options['thermostat_temperature_K'],
            'thermostat_damping_fs':options['thermostat_damping_fs'],
            'max_steps':math.ceil(options['rollout_time_ps']*1000/30),
            'short_steps':math.ceil(options['rollout_short_time_ps']*1000/30),
            'save_every':options['rollout_save_every'],
            'limits':{'minimum_distance_A':.5*audit['minimum_distance_A']['min'],
                      'maximum_step_displacement_A':max(1.,10*audit['max_displacement_A']['max']),
                      'minimum_prethermostat_temperature_K':.1*options['thermostat_temperature_K'],
                      'maximum_prethermostat_temperature_K':10*options['thermostat_temperature_K']},
            'reference_limit':'Static test ensemble only; shuffled pairs do not define reference dynamic correlations.',
            'angle_neighbor_cutoff_A':2.5,'rdf_rmax_A':5.,'rdf_bins':100,'angle_bins':90,
            'structural_sampling':'every save_every steps after short_steps burn-in, surviving trajectories only'}


@torch.no_grad()
def rollout(model,record,protocol,device,output,number):
    data=collate_geometry([record]).to(device)
    for key in ['displacements','update_velocities']:del data[key]
    data.cutoff_radius=float(model.config['edge_cutoff'])
    cell=data.cell[0];inv=torch.linalg.inv(cell);z=data.atomic_numbers.reshape(-1).cpu().numpy()
    torch.manual_seed(protocol['random_seed']+number)
    if device.type=='cuda':torch.cuda.manual_seed_all(protocol['random_seed']+number)
    temperature=Temperature('real',data.num_nodes,3).to(device)
    thermostat=CSVRThermostat(protocol['target_temperature_K'],30.,protocol['thermostat_damping_fs'],
                              temperature,protocol['max_steps']).to(device)
    data.pos=(data.pos@inv).remainder(1.)@cell
    snapshots=[data.pos.cpu().numpy().copy()];velocities=[data.velocities.cpu().numpy().copy()];times=[0.]
    shapes=[];missing=[];status='completed';reason=None;reached=0
    history=[];limits=protocol['limits'];started=time.perf_counter();short=None
    for step in range(1,protocol['max_steps']+1):
        data.update_edge_index()
        if data.num_edges==0:status='unstable';reason='empty_graph';break
        distances=(data.pos[data.edge_index[1]]-data.pos[data.edge_index[0]]+data.shifts).norm(dim=-1)
        min_distance=float(distances.min())
        if min_distance<limits['minimum_distance_A']:status='unstable';reason='atomic_overlap';break
        prediction=model(data).target*model.rms_targets.repeat_interleave(3)
        if not torch.isfinite(prediction).all():status='unstable';reason='nonfinite_prediction';break
        max_displacement=float(prediction[:,:3].norm(dim=-1).max())
        data.velocities=prediction[:,3:].clone()
        pre_temp=temperature(data)
        if max_displacement>limits['maximum_step_displacement_A']:
            status='unstable';reason='large_step_displacement';break
        if not limits['minimum_prethermostat_temperature_K']<=pre_temp<=limits['maximum_prethermostat_temperature_K']:
            status='unstable';reason='prethermostat_temperature';break
        data.pos=((data.pos+prediction[:,:3])@inv).remainder(1.)@cell
        data=thermostat(data,step);reached=step
        if not torch.isfinite(data.velocities).all():status='unstable';reason='nonfinite_thermostat';break
        post_temp=temperature(data)
        history.append([step,pre_temp,post_temp,min_distance,max_displacement])
        if step%protocol['save_every']==0 or step==protocol['max_steps']:
            pos=data.pos.cpu().numpy().copy()
            snapshots.append(pos);velocities.append(data.velocities.cpu().numpy().copy());times.append(step*.03)
            if step>protocol['short_steps']:
                shape,coordination=structure(pos,cell.cpu().numpy(),z);shapes.append(shape);missing.append(coordination)
        if step==protocol['short_steps']:
            short={'passed':True,'steps':step,'time_ps':step*.03,'seconds':time.perf_counter()-started}
            write_json(output/'short_check.json',short)
        if step%100==0:
            print(json.dumps({'rollout':number,'step':step,'time_ps':step*.03,'temperature_K':post_temp}),flush=True)
            write_json(output/'progress.json',{'step':step,'time_ps':step*.03,'temperature_K':post_temp})
    # Check the last updated structure as well (no next iteration at horizon).
    if status=='completed':
        data.update_edge_index()
        distance=(data.pos[data.edge_index[1]]-data.pos[data.edge_index[0]]+data.shifts).norm(dim=-1)
        if len(distance)==0 or float(distance.min())<limits['minimum_distance_A']:
            status='unstable';reason='final_atomic_overlap'
    if short is None:
        short={'passed':False,'steps':reached,'time_ps':reached*.03,'reason':reason}
        write_json(output/'short_check.json',short)
    np.savez_compressed(output/'trajectory.npz',positions=np.array(snapshots),velocities=np.array(velocities),
                        time_ps=np.array(times),atomic_numbers=z,cell=cell.cpu().numpy(),
                        history=np.array(history).reshape(-1,5),
                        history_columns=np.array(['step','pre_temperature_K','post_temperature_K','minimum_distance_A','max_displacement_A']))
    result={'initial_test_index':int(record.frame_id[0]),'thermostat_seed':protocol['random_seed']+number,
            'status':status,'reason':reason,'steps':reached,'time_ps':reached*.03,'short_check':short,
            'seconds':time.perf_counter()-started,'structural_samples':len(shapes),'structure':average_structures(shapes),
            'missing_coordination':{key:sum(item[key]['missing_neighbors'] for item in missing) for key in ['O-Si-O','Si-O-Si']}}
    write_json(output/'summary.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--skip-rollouts',action='store_true')
    p.add_argument('--max-test-batches',type=int)
    args=p.parse_args();torch.set_num_threads(1);torch.set_default_dtype(torch.float32)
    device=torch.device(args.device);GLOBAL_DEVICE.device=device
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    digest=hashlib.sha256((args.cache/'manifest.json').read_bytes()).hexdigest()
    if digest!=checkpoint['metadata']['cache_manifest_sha256']:raise ValueError('Evaluation cache changed')
    model=EfficientTrajCastModel(config=checkpoint['model_config'],rms_targets=checkpoint['rms_targets'].tolist()).to(device)
    model.load_state_dict(checkpoint['model_state_dict'],strict=True);model.eval()
    args.output.mkdir(parents=True,exist_ok=True);test=MDPairs(args.cache,'test')
    loader,_=batches(test,4,0,0,False)
    errors=evaluate(model,loader,device,args.max_test_batches)
    errors.update({'checkpoint':str(args.checkpoint),'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   'selected_step':checkpoint['step'],'test_pairs':len(test),'partial_test':args.max_test_batches is not None})
    write_json(args.output/'test_errors.json',errors);print(json.dumps({'test':errors}),flush=True)
    if args.skip_rollouts:return
    protocol=json.loads(args.protocol.read_text());write_json(args.output/'protocol.json',protocol)
    reference_path=args.output.parent/'test_structure_reference.json'
    if not reference_path.exists():
        shapes=[];coordination=[]
        for i in range(len(test)):
            record=test.record(i);shape,counts=structure(record['pos'].numpy(),record['cell'][0].numpy(),record['atomic_numbers'].reshape(-1).numpy())
            shapes.append(shape);coordination.append(counts)
        write_json(reference_path,{'test_pairs':len(test),'structure':average_structures(shapes),
                                  'reference_type':'shuffled static ensemble',
                                  'missing_coordination':{key:sum(item[key]['missing_neighbors'] for item in coordination) for key in ['O-Si-O','Si-O-Si']}})
    results=[]
    for number,index in enumerate(protocol['test_indices']):
        folder=args.output/f'rollout_{number:02d}';folder.mkdir(exist_ok=True)
        if (folder/'summary.json').exists():result=json.loads((folder/'summary.json').read_text())
        else:result=rollout(model,test[index],protocol,device,folder,number)
        results.append(result)
        write_json(args.output/'progress.json',{'completed_trajectories':len(results),'total':len(protocol['test_indices'])})
    reference=json.loads(reference_path.read_text())['structure']
    summary={'test_errors':errors,'rollouts':results,'completed':sum(r['status']=='completed' for r in results),
             'short_passed':sum(r['short_check']['passed'] for r in results),'total':len(results),
             'mean_structure':average_structures([r['structure'] for r in results if r['structure']]),
             'ensemble_limit':'Surviving rollouts only; failures and survival counts are reported separately.'}
    summary['structure_l1_vs_reference']={key:float(np.mean(np.abs(np.array(value)-reference[key])))
                                            for key,value in summary['mean_structure'].items()}
    write_json(args.output/'assessment_complete.json',summary)


if __name__=='__main__':main()
