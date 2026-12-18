#!/usr/bin/env python3
"""Check spectra under the deployed NumPy version and real control chunks."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from trajcast.finetuning.paper_assess import spectrum,ChunkedVelocities


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--control',type=Path,action='append',default=[]);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    n=1024;k=32;dt=30.;wave=np.sin(2*np.pi*k*np.arange(n)/n)
    z=np.array([8,14]);velocity=np.broadcast_to(wave[:,None,None],(n,2,3)).copy()
    # Also exercise the removed-API case in older NumPy environments.
    original=getattr(np,'trapz',None)
    if original is not None:delattr(np,'trapz')
    try:
        spectrum(velocity,z,dt,args.output/'known_frequency.npz')
        values=np.load(args.output/'known_frequency.npz');frequency=values['frequency_cm_inverse']
        expected=k/(n*dt*1e-15)/29979245800.
        for label in ['O','Si']:
            assert abs(frequency[np.argmax(values[label])]-expected)<1e-8
            integral=sum(.5*(float(a)+float(b))*float(dx) for a,b,dx in zip(values[label][:-1],values[label][1:],np.diff(frequency)))
            assert abs(integral-1)<1e-10
        controls=[]
        for i,folder in enumerate(args.control):
            reader=ChunkedVelocities(folder);system=np.load(folder/'system.npz')
            result=spectrum(reader,system['atomic_numbers'],30.,args.output/f'control{i}_vdos.npz')
            assert result['available'] and len(reader)==3334
            controls.append({'input':str(folder),'frames':len(reader),'result':result})
        report={'passed':True,'numpy':np.__version__,'python':sys.version.split()[0],
                'legacy_trapz_available_during_test':hasattr(np,'trapz'),
                'frequency_and_integral_verified':True,'real_control_data':controls}
        (args.output/'checks_passed.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
    finally:
        if original is not None:setattr(np,'trapz',original)


if __name__=='__main__':main()
