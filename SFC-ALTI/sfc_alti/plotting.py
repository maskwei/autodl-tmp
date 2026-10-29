from pathlib import Path
import numpy as np
import pandas as pd
from .io_utils import ROOT

def result_table(summary):
    rows=[]
    for method,data in summary['methods'].items():
        rows.append({'method':method,'Comp':data['comp']['mean'],'Comp CI low':data['comp']['ci_low'],
            'Comp CI high':data['comp']['ci_high'],'Suff':data['suff']['mean'],'Suff CI low':data['suff']['ci_low'],
            'Suff CI high':data['suff']['ci_high'],'delta Comp':data['comp_difference_vs_original']['mean'],
            'delta Suff':data['suff_difference_vs_original']['mean'],'n':data['comp']['n']})
    return pd.DataFrame(rows)

def export_summary(summary,outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path=Path(outdir)
    if not path.resolve().is_relative_to(ROOT):raise ValueError('Output must remain in independent project')
    path.mkdir(parents=True,exist_ok=True)
    table=result_table(summary)
    table.to_csv(path/'comparison.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    x=[0]+summary['protocol']['ratios']
    for method,data in summary['methods'].items():
        for ax,kind in zip(axes,['comp','suff']):
            ax.plot(x,data[kind+'_mean_curve'],marker='.',label=method)
            intervals=data[kind+'_curve_ci']
            ax.fill_between(x,[r['ci_low'] for r in intervals],[r['ci_high'] for r in intervals],alpha=.10)
    for ax,kind in zip(axes,['comp','suff']):
        ax.set(xlabel='Fraction of content tokens',ylabel='Original-class probability drop',title=kind)
    axes[1].legend(fontsize=7)
    fig.suptitle('Synthetic fixture: software check only' if summary['fixture_only'] else 'Held-out evaluation')
    fig.tight_layout();fig.savefig(path/'comp_suff_curves.png',dpi=160);plt.close(fig)
    return table
