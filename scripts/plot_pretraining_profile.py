#!/usr/bin/env python3
"""Render measured CPU label costs and observed production data waits."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    project=Path(__file__).resolve().parents[1]
    pointer=json.loads((project/'validation/pretraining_profile_current.json').read_text())
    root=Path(pointer['root']);data=json.loads((root/'cpu_report.json').read_text())
    logs=json.loads((root/'training_wait_report.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    phases=['Velocity sampling','Current derivatives','Future neighbor search','Future CPQ + derivatives','Other preparation']
    colors=['#88bde6','#4378ad','#e27a3f','#72ad83','#bbbbbb'];values=[]
    for kind in ['current_only','three_times']:
        profile=data['profiles'][kind];stages=profile['stages'];factor=1000/profile['samples']
        seconds=lambda k:stages.get(k,{}).get('seconds',0)
        vals=[seconds('velocity_sampling')*factor,seconds('current_derivative')*factor,
              seconds('future_neighbor_rebuild')*factor,(seconds('future_static_cpq')+seconds('future_derivative'))*factor]
        vals.append(seconds('sample_total')*factor-sum(vals));values.append(vals)
    values=np.array(values);left=np.zeros(2)
    for j,(name,color) in enumerate(zip(phases,colors)):
        axes[0].barh([0,1],values[:,j],left=left,color=color,label=name);left+=values[:,j]
    axes[0].set_yticks([0,1],['Current only','Three times']);axes[0].invert_yaxis()
    axes[0].set_xlabel('CPU preparation per sample (ms; instrumented)')
    axes[0].set_title('384 structures, 1,536 velocity draws');axes[0].legend(loc='upper right',fontsize=8)
    for i,total in enumerate(left):axes[0].text(total+.2,i,f'{total:.2f} ms',va='center',fontsize=9)
    axes[0].set_xlim(0,30);labels=[];waits=[]
    for kind in ['current_only','three_times']:
        for j,row in enumerate(r for r in logs['records'] if r['kind']==kind):
            labels.append(('Current' if kind=='current_only' else 'Three times')+f" / seed{row.get('seed',42+j)}")
            waits.append(100*row['metrics']['train']['data_wait_fraction'])
    axes[1].barh(labels,waits,color=['#4378ad','#4378ad','#e27a3f','#e27a3f']);axes[1].invert_yaxis()
    axes[1].set_xlim(0,100);axes[1].set_xlabel('Observed training time waiting for data (%)')
    axes[1].set_title('Production logs: latest 10 epochs per run')
    for i,value in enumerate(waits):axes[1].text(value+1,i,f'{value:.1f}%',va='center')
    for axis in axes:axis.spines[['top','right']].set_visible(False)
    for extension in ['png','pdf']:fig.savefig(root/f'pretraining_profile.{extension}',dpi=180)
    print(root/'pretraining_profile.png')


if __name__=='__main__':main()
