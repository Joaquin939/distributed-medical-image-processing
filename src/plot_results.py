from pathlib import Path
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'results/benchmarks/summary_results.csv'
OUT = ROOT / 'results/figures'
OUT.mkdir(parents=True, exist_ok=True)
with SOURCE.open(newline='') as f:
    rows = list(csv.DictReader(f))
for r in rows:
    for k in ('workers','threads','batch_size'):
        r[k] = int(r[k])
    for k in ('mean_time_s','std_time_s','speedup','efficiency_percent','mean_load_balance'):
        r[k] = float(r[k]) if r[k] else float('nan')
assert len(rows) == 18
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

def save(fig, ax, name, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ('png','pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

base = next(r for r in rows if r['method']=='sequential')
for metric, name, ylabel in [('mean_time_s','01_scalability_time','Execution time (s)'),('speedup','02_speedup','Speedup'),('efficiency_percent','03_efficiency','Parallel efficiency (%)'),('mean_load_balance','04_load_balance','Load balance (%)')]:
    fig, ax = plt.subplots(figsize=(7,4.2))
    for method in ('static','dynamic'):
        group = sorted((r for r in rows if r['method']==method and r['threads']==1),key=lambda r:r['workers'])
        x=[r['workers'] for r in group]; y=[r[metric] for r in group]
        if metric=='mean_time_s':
            ax.errorbar(x,y,yerr=[r['std_time_s'] for r in group],marker='o',capsize=4,label=f'MPI {method.title()}')
        else:
            ax.plot(x,y,marker='o',label=f'MPI {method.title()}')
    if metric=='mean_time_s': ax.axhline(base[metric],linestyle='--',label='Sequential baseline')
    ax.set_xticks([2,4,6,8]); ax.set_ylim(bottom=0)
    save(fig,ax,name,'MPI workers (dynamic: +1 manager)',ylabel)

fig,ax=plt.subplots(figsize=(7,4.2))
for method in ('static','dynamic'):
    group=sorted((r for r in rows if r['method']==method and r['workers']*r['threads']==8 and (method=='static' or r['batch_size']==16)),key=lambda r:r['workers'])
    ax.errorbar(range(3),[r['mean_time_s'] for r in group],yerr=[r['std_time_s'] for r in group],marker='o',capsize=4,label=method.title())
ax.set_xticks(range(3),['2 × 4','4 × 2','8 × 1']); ax.set_ylim(bottom=0)
save(fig,ax,'05_hybrid_comparison','Workers × threads (8 processing threads)','Execution time (s)')

group=sorted((r for r in rows if r['method']=='dynamic' and r['workers']==4 and r['threads']==2),key=lambda r:r['batch_size'])
for metric,name,ylabel in [('mean_time_s','06_batch_time','Execution time (s)'),('mean_load_balance','07_batch_balance','Load balance (%)')]:
    fig,ax=plt.subplots(figsize=(7,4.2)); x=list(range(len(group))); y=[r[metric] for r in group]
    if metric=='mean_time_s': ax.errorbar(x,y,yerr=[r['std_time_s'] for r in group],marker='o',capsize=4,label='Hybrid dynamic')
    else: ax.plot(x,y,marker='o',label='Hybrid dynamic')
    ax.set_xticks(x,[str(r['batch_size']) for r in group])

    if metric == 'mean_time_s':
        ax.set_ylim(19, 22)
    else:
        ax.set_ylim(98, 100.2)
    save(fig,ax,name,'Batch size (images)',''+ylabel)
print(f'Generated 7 figures in PNG and PDF: {OUT}')
