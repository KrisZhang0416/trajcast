from pathlib import Path
from datetime import datetime,timezone
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,ScalarFormatter,LogLocator,FuncFormatter,NullFormatter

import argparse
parser=argparse.ArgumentParser(description='Plot seed42 X100 baseline, tau0 and tau2 validation curves for four Y fractions.')
parser.add_argument('--study-root',type=Path,default=Path('/mnt/shared-storage-gpfs2/ailab-omnimat-shared/zhangyusu/TrajCast-MD/quartz_studies'))
parser.add_argument('--output',type=Path,default=Path('figures/seed42_x100_baseline_tau0_tau2'))
args=parser.parse_args()
q=args.study_root
out=args.output
out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
labels={'baseline':'Baseline (scratch)','tau0':r'Fine-tune $\tau=0$','tau2':r'Fine-tune $\tau=2$'}
colors={'baseline':'#586174','tau0':'#2276b5','tau2':'#e07b22'}
summary={'generated_utc':datetime.now(timezone.utc).isoformat(),'seed':42,'pretraining_X_percent':100,'min_epoch':50,
         'xscale':'log','yscale':'log','metric':'validation normalized MSE','smoothing':False,'cases':{}}
raw=[];data={}
for y in [100,50,25,10]:
    if y>=50:
        fraction={100:'full',50:'half'}[y]
        paths={'baseline':q/f'x100-tau0-pre1000-speedrefine-20261221-020018/seed42/scratch_{fraction}/{fraction}/metrics.jsonl',
               'tau0':q/f'x100-tau0-ft-lr1e-2-seed42-1000ep-20261221-170530/seed42/finetune_{fraction}/metrics.jsonl'}
    else:
        parent=q/'tau0-s43-y100-y50_s42-y25-y10-lr1e-2-20261221-200316/runs/seed42'
        paths={'baseline':parent/f'scratch_y{y:03d}/metrics.jsonl','tau0':parent/f'finetune_y{y:03d}/metrics.jsonl'}
    paths['tau2']=q/(f'seed42-priority-deadline-20261222-061237/runs/tau2_x100_y010/training/metrics.jsonl' if y==10 else f'tau2-highlr-reruns-seed42-20261222-1045/runs/y{y:03d}/training/metrics.jsonl')
    data[y]={};summary['cases'][str(y)]={}
    for series,path in paths.items():
        rows={}
        if path.exists():
            for line in path.read_text().splitlines():
                if not line.strip():continue
                try:row=json.loads(line)
                except json.JSONDecodeError:continue
                value=(row.get('val') or {}).get('normalized_mse')
                if value is not None:rows[int(row['epoch'])]=float(value)
        points=[(ep,value) for ep,value in sorted(rows.items()) if ep>=50 and value>0]
        data[y][series]=points
        summary['cases'][str(y)][series]={'path':str(path),'latest_epoch':max(rows) if rows else None,
            'latest_val_loss':rows[max(rows)] if rows else None,'best_epoch':min(rows,key=rows.get) if rows else None,
            'best_val_loss':min(rows.values()) if rows else None,'plotted_points':len(points)}
        raw += [{'Y_percent':y,'series':series,'epoch':ep,'validation_normalized_mse':value} for ep,value in sorted(rows.items())]

def draw(ax,y,individual=False):
    pending=[]
    for series,points in data[y].items():
        if not points:
            pending.append(labels[series]);continue
        xs,ys=zip(*points)
        ax.plot(xs,ys,label=f'{labels[series]} (ep {xs[-1]})',color=colors[series],lw=1.6,alpha=.95)
    ax.set_xscale('log');ax.set_yscale('log');ax.set_xlim(50,1000)
    ax.xaxis.set_major_locator(FixedLocator([50,100,200,500,1000]));ax.xaxis.set_major_formatter(ScalarFormatter());ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10,subs=[1,2,3,4,5,6,7,8,9]));ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{value:.4g}'));ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('Epoch (log scale)');ax.set_ylabel('Validation normalized MSE (log scale)')
    ax.set_title((f'Quartz | seed 42 | X=100% | Y={y}%\nBaseline vs fine-tuning, epoch 50 onward' if individual else f'Y={y}% ({y*50:,} training pairs)'),pad=10)
    ax.grid(True,which='both',alpha=.22);ax.legend(frameon=False,fontsize=10 if individual else 9)
    if pending:ax.text(.02,.03,'No curve from epoch50 yet: '+', '.join(pending),transform=ax.transAxes,fontsize=9)

for y in data:
    fig,ax=plt.subplots(figsize=(8.2,5.4),layout='constrained');draw(ax,y,individual=True)
    stem=f'seed42_X100_Y{y:03d}_baseline_tau0_tau2_loglog_from50'
    for ext in ['png','pdf']:fig.savefig(out/f'{stem}.{ext}',dpi=200)
    plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(13,9.6),layout='constrained')
for ax,y in zip(axes.flat,data):draw(ax,y)
fig.suptitle('Quartz | seed 42 | X=100% | baseline vs τ=0 and τ=2\nValidation loss, log–log axes, epoch 50 onward',fontsize=15)
stem='seed42_X100_all_Y_baseline_tau0_tau2_loglog_from50'
for ext in ['png','pdf']:fig.savefig(out/f'{stem}.{ext}',dpi=200)
plt.close(fig)
(out/'curve_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (out/'curve_data.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(raw[0]));writer.writeheader();writer.writerows(raw)
for y,series in summary['cases'].items():print('Y='+y, {name:d['latest_epoch'] for name,d in series.items()})
print(out/f'{stem}.png')
