"""Temporal label mathematics, boundary topology, no leakage and head isolation."""
import json
from pathlib import Path

import pytest
import torch
from ase import Atoms
from e3nn import o3

from trajcast.pretraining.prepare import prepare_atoms
from trajcast.pretraining.geometry import LABEL_VERSION
from trajcast.pretraining.data import collate_geometry
from trajcast.pretraining.temporal import TemporalGeometryDataset, TemporalGeometryModel, TemporalLoss, moved_labels


@pytest.fixture
def dataset(tmp_path):
    torch.set_default_dtype(torch.float32);torch.set_num_threads(1);torch.manual_seed(43)
    atoms=Atoms('SiO2',positions=[[.00001,.2,.3],[1.6,.3,.4],[.5,1.7,.6]],cell=[4.,4.,4.],pbc=True)
    record=prepare_atoms(atoms,'test',cutoff=3.5,min_atoms=1)
    torch.save([record],tmp_path/'shard.pt')
    meta={'structure_id':'test','shard':'shard.pt','offset':0,'n_atoms':3,
          'n_edges':record['edge_index'].shape[1],'n_queries':len(record['center_index'])}
    manifest={'label_version':LABEL_VERSION,'atom_type_mapper':{8:0,14:1},'cutoff':3.5,'sigma':1.75,
              'splits':{'train':{'records':[meta]}}}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    return TemporalGeometryDataset(tmp_path,'train',draws=2,seed=42)


def test_current_labels_unchanged_and_future_derivative(dataset):
    data=dataset[0]
    torch.testing.assert_close(data.temporal_targets[:,0],data.geometry_targets,rtol=0,atol=0)
    record=dataset.record(0)
    torch.testing.assert_close(data.pos,record['positions'],rtol=0,atol=0)
    assert data.temporal_targets.shape==(6,3,18)
    for t in [5.,10.]:
        args=(data.pos.double(),data.velocities.double(),data.atomic_numbers,data.cell.double(),data.pbc,3.5,1.75)
        labels,_,_=moved_labels(*args,t)
        plus,_,_=moved_labels(*args,t+.01)
        minus,_,_=moved_labels(*args,t-.01)
        torch.testing.assert_close(labels[:,9:],(plus[:,:9]-minus[:,:9])/.02,atol=1e-9,rtol=1e-5)


def test_temporal_rotation_and_rebuilt_cutoff_edges(dataset):
    d=dataset[0];rotation=-o3.rand_matrix().double()
    args=(d.pos.double(),d.velocities.double(),d.atomic_numbers,d.cell.double(),d.pbc,3.5,1.75)
    ir=o3.Irreps('0e+1o+2e+0e+1o+2e').D_from_matrix(rotation)
    for t in [0.,5.,10.]:
        a,_,_=moved_labels(*args,t)
        b,_,_=moved_labels(d.pos.double()@rotation.T,d.velocities.double()@rotation.T,d.atomic_numbers,
                           d.cell.double()@rotation.T,d.pbc,3.5,1.75,t)
        torch.testing.assert_close(b,a@ir.T,atol=1e-7,rtol=1e-5)
    pos=torch.tensor([[0.,0.,0.],[3.6,0.,0.]])
    velocity=torch.tensor([[0.,0.,0.],[-.02,0.,0.]])
    numbers=torch.tensor([8,14]);cell=torch.eye(3)*20;pbc=torch.zeros(3,dtype=torch.bool)
    a,_,edges0=moved_labels(pos,velocity,numbers,cell,pbc,3.5,1.75,0.)
    b,_,edges1=moved_labels(pos,velocity,numbers,cell,pbc,3.5,1.75,10.)
    assert edges0==0 and edges1==2
    assert a.count_nonzero()==0 and b.count_nonzero()>0


def tiny_config():
    return {'num_chem_elements':2,'edge_cutoff':3.5,'num_edge_rbf':4,'num_edge_poly_cutoff':6,
            'vel_max':.04,'num_vel_rbf':4,'max_rotation_order':2,'num_hidden_channels':8,
            'num_mp_layers':2,'avg_num_neighbors':10.,'o3_backend':'e3nn','units':'real',
            'edge_mlp_kwargs':{'n_neurons':[8],'activation':'silu'},
            'vel_mlp_kwargs':{'n_neurons':[8],'activation':'silu'},
            'conserve_ang_mom':False,'net_lin_mom':[0.,0.,0.],'net_ang_mom':[0.,0.,0.]}


def test_model_no_future_input_and_frozen_current(dataset):
    data=collate_geometry([dataset[0]])
    model=TemporalGeometryModel(tiny_config(),8)
    original=model.current(data.clone()).detach()
    prediction=model(data.clone())
    assert prediction.shape==(6,3,18)
    torch.testing.assert_close(prediction[:,0],original,rtol=0,atol=0)
    changed=data.clone();changed.temporal_targets=torch.randn_like(data.temporal_targets)
    torch.testing.assert_close(model(changed),prediction,rtol=0,atol=0)
    rotation=o3.rand_matrix()
    changed=data.clone();changed.pos=changed.pos@rotation.T
    changed.shifts=changed.shifts@rotation.T;changed.velocities=changed.velocities@rotation.T
    matrix=model.current.head.irreps_out.D_from_matrix(rotation)
    torch.testing.assert_close(model(changed),prediction@matrix.T,atol=2e-5,rtol=1e-4)
    old={k:v.clone() for k,v in model.current.state_dict().items()}
    model.freeze_current(True)
    criterion=TemporalLoss(torch.ones((3,6)),[0.,5.,10.])
    optimizer=torch.optim.Adam(model.future.parameters(),lr=.01)
    optimizer.zero_grad();loss,_,_=criterion(model(data.clone()),data);loss.backward();optimizer.step()
    for key,value in model.current.state_dict().items():torch.testing.assert_close(value,old[key],rtol=0,atol=0)
    assert all(p.grad is None for p in model.current.parameters())
    model.freeze_current(False);optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.001)
    optimizer.zero_grad();loss,_,_=criterion(model(data.clone()),data);loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.current.parameters())
