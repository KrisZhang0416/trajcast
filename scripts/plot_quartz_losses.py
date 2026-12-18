#!/usr/bin/env python3
"""Export observed formal-run losses, keeping CUDA pilots out of the curves."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);args=p.parse_args()
    output=args.study/'plots';output.mkdir(exist_ok=True);curves={};raw=[];hashes={}
    cases=['ft_full','scratch_full','ft_half','scratch_half']
    for seed in [42,43]:
        log=args.study/f'seed{seed}/run.log';stage=None;training={case:[] for case in cases}
        for line in log.read_text().splitlines():
            try:entry=json.loads(line)
            except (ValueError,TypeError):continue
            if not isinstance(entry,dict):continue
            if entry.get('stage'):stage=entry
            if stage and stage.get('stage')=='training' and 'train_normalized_mse' in entry:
                training[stage['case']].append((entry['step'],entry['train_normalized_mse']))
        hashes[str(log)]=hashlib.sha256(log.read_bytes()).hexdigest()
        for case in cases:
            folder=args.study/f'seed{seed}'/case;path=folder/'metrics.jsonl'
            metrics=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            validation=[(row['step'],row['val']['normalized_mse']) for row in metrics]
            metadata=json.loads((folder/'run_config.json').read_text());options=metadata['options']
            pairs_per_step=options['batch_size']*options['gradient_accumulation'];n=metadata['train_pairs']
            assert len(training[case])==200 and [x[0] for x in training[case]]==list(range(100,20001,100))
            assert [x[0] for x in validation]==list(range(0,20001,1000))
            curves[seed,case]={'train':np.array(training[case]),'val':np.array(validation)}
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            for split,points in [('train',training[case]),('validation',validation)]:
                raw.extend({'seed':seed,'case':case,'split':split,'optimizer_step':int(step),
                    'equivalent_epochs':step*pairs_per_step/n,'normalized_mse':loss} for step,loss in points)
    with (output/'loss_curves.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(raw[0]));writer.writeheader();writer.writerows(raw)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','savefig.facecolor':'white'})
    colors={'ft':'#2563eb','scratch':'#e57b25'}
    def decorate(ax,title):
        ax.set_title(title,pad=11);ax.set_yscale('log');ax.set_xlim(0,20500);ax.set_ylim(.012,1.3)
        ax.set_xticks([0,5000,10000,15000,20000]);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v/1000:g}k' if v else '0'))
        ax.set_yticks([.02,.05,.1,.2,.5,1]);ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
        ax.grid(True,which='major',color='#dce2e8',linewidth=.7);ax.set_xlabel('Optimizer updates')
        ax.set_ylabel('Normalized MSE (log scale)')
    fig,axes=plt.subplots(1,2,figsize=(13,5.3),sharey=True)
    final={}
    for ax,fraction,title in zip(axes,['full','half'],['Full data: 5,000 pairs (~32 epochs)','Half data: 2,500 pairs (~64 epochs)']):
        decorate(ax,title)
        for mode,label in [('ft','Fine-tune'),('scratch','Baseline')]:
            case=mode+'_'+fraction;color=colors[mode]
            for split,style,width in [('train','--',1.1),('val','-',2.3)]:
                x=curves[42,case][split][:,0];assert np.array_equal(x,curves[43,case][split][:,0])
                ys=np.stack([curves[seed,case][split][:,1] for seed in [42,43]])
                mean=ys.mean(0)
                ax.plot(x,mean,style,color=color,linewidth=width,alpha=.7 if split=='train' else 1,
                        label=label+(' | train' if split=='train' else ' | validation'))
                if split=='val':
                    ax.fill_between(x,ys.min(0),ys.max(0),color=color,alpha=.13,linewidth=0)
                    ax.scatter(x[-1],mean[-1],color=color,s=22,zorder=5)
                    final[case]=float(mean[-1])
        ax.legend(loc='upper right',fontsize=9,framealpha=.92)
    fig.suptitle('Quartz 30 fs: completed 20,000-update study',fontsize=15,y=.99)
    fig.text(.5,.015,'Means of seeds 42 and 43; shading = seed range. Train: logged 100-update window means; validation: every 1,000 updates.',
             ha='center',fontsize=9,color='#4b5563')
    fig.tight_layout(rect=[0,.045,1,.95])
    for extension in ['png','pdf','svg']:fig.savefig(output/f'quartz_loss_overview.{extension}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5.6),sharex=True,sharey=True)
    case_colors={'ft_full':'#2563eb','ft_half':'#08a5a8',
                 'scratch_full':'#ed8b16','scratch_half':'#c24b43'}
    labels={'ft_full':'Fine-tune | Full','ft_half':'Fine-tune | Half',
            'scratch_full':'Baseline | Full','scratch_half':'Baseline | Half'}
    for ax,seed in zip(axes,[42,43]):
        decorate(ax,f'Seed {seed}')
        inset=ax.inset_axes([.52,.54,.44,.40])
        for case in cases:
            curve=curves[seed,case];color=case_colors[case]
            ax.plot(*curve['train'].T,'--',color=color,alpha=.55,lw=1)
            ax.plot(*curve['val'].T,'-',color=color,lw=2,marker='o',markersize=2.3)
            tail=curve['val'][curve['val'][:,0]>=15000]
            inset.plot(*tail.T,color=color,lw=1.5,marker='o',markersize=2.3)
        inset.set_title('Validation: last 5k updates',fontsize=8,pad=3)
        inset.set_xlim(14800,20200);inset.set_ylim(.015,.033)
        inset.set_xticks([15000,20000],labels=['15k','20k'])
        inset.set_yticks([.016,.024,.032]);inset.tick_params(labelsize=7)
        inset.grid(color='#e5e7eb',lw=.5)
    handles=[Line2D([0],[0],color=case_colors[case],lw=2,label=labels[case])
             for case in ['ft_full','ft_half','scratch_full','scratch_half']]
    handles.extend([Line2D([0],[0],color='#555555',lw=2,label='Validation'),
                    Line2D([0],[0],color='#555555',lw=1,ls='--',label='Training')])
    fig.suptitle('Quartz 30 fs: full and half data, separated by seed',fontsize=15,y=.99)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.93),ncol=3,fontsize=9,frameon=False)
    fig.text(.5,.015,'Full = 5,000 pairs; Half = 2,500 pairs. Solid: validation; dashed: training. Insets show validation loss on a linear scale.',
             ha='center',fontsize=9,color='#4b5563')
    fig.subplots_adjust(left=.065,right=.99,bottom=.15,top=.79,wspace=.12)
    for extension in ['png','pdf','svg']:fig.savefig(output/f'quartz_loss_by_seed.{extension}',dpi=180)
    plt.close(fig)
    audit={'study':str(args.study),'training_points':1600,'validation_points':168,'pilot_points_excluded':True,
           'additional_smoothing':False,'shading':'min/max of two seeds, not a confidence interval',
           'definition':'mean squared error of train-RMS-normalized displacement and future-velocity components',
           'final_mean_validation_mse':final,'source_sha256':hashes}
    (output/'plot_metadata.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({'output':str(output),'final_mean_validation_mse':final},indent=2))


if __name__=='__main__':main()
