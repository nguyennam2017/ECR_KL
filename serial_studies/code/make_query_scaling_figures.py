"""Audit deterministic extensions and plot the frozen balanced-rank study."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator
from experiment_common import ROOT,sha256,write_json,now
from summarize_experiments import read_study,mean_interval,wilson
from figure_style import FigureStyle,PALETTE,apply_publication_style,create_subplots,finalize_figure


def main():
    base_config=ROOT/'configs/query_scaling.json';ext_config=ROOT/'configs/query_scaling_extension.json'
    base_dir=ROOT/'results/query_scaling';ext_dir=ROOT/'results/query_scaling_extension'
    cfg=json.loads(base_config.read_text());ext=json.loads(ext_config.read_text())
    base,_=read_study(base_config,base_dir);extended,_=read_study(ext_config,ext_dir)
    # Extension means the same sample path, not a new seed or altered prefix.
    checks=[]
    for f in ext['fixtures']:
        for seed in ext['seeds']:
            name=f"{f['name']}_s{seed:04d}_full.jsonl"
            original=[json.loads(x) for x in (base_dir/'raw'/name).read_text().splitlines()]
            continuation=[json.loads(x) for x in (ext_dir/'raw'/name).read_text().splitlines()]
            assert continuation[:len(original)]==original,(f['name'],seed)
            checks.append(dict(fixture=f['name'],seed=seed,checkpoints=len(original),prefix_identical=True))
    write_json(ext_dir/'prefix_replay_check.json',dict(timestamp=now(),checks=checks,n_prefixes=len(checks)))
    final=[];rows=[]
    for f in cfg['fixtures']:
        is_extended=f['name'] in {x['name'] for x in ext['fixtures']}
        horizon=ext['horizon'] if is_extended else cfg['horizon']
        frame=extended if is_extended else base
        part=frame[(frame.fixture==f['name'])&(frame.t==horizon)].copy()
        early=base[(base.fixture==f['name'])&(base.t==cfg['horizon'])]
        assert len(part)==len(cfg['seeds']) and set(part.seed)==set(cfg['seeds'])
        part['final_horizon']=horizon;final.append(part)
        q,h=mean_interval(part.queries);earlyq,earlyh=mean_interval(early.queries)
        k=int(part.completed_correct.sum());n=len(part);lo,hi=wilson(k,n)
        bm=cfg['benchmarks'][f['name']]
        rows.append(dict(fixture=f['name'],d=f['d'],r=f['r'],horizon=horizon,n=n,completed_at_2m=int(early.completed_correct.sum()),
            active_ordering_at_2m=int((early.phase=='ordering').sum()),completed_final=k,wilson_low=lo,wilson_high=hi,
            Q_final=q,Q_half95=h,Q_at_2m=earlyq,Q_at_2m_half95=earlyh,c_dr=bm['c_dr'],expected_query_bound=bm['expected_query_bound'],
            Q_over_c=q/bm['c_dr'],Q_over_dlogd=q/(f['d']*np.log2(f['d'])),
            last_rebuild_median=float(part.last_rebuild.median()),last_rebuild_max=int(part.last_rebuild.max())))
    final_df=pd.concat(final,ignore_index=True)
    for col in ['basis','partner','sigma','N','S','n','s','ordering_s']:final_df[col]=final_df[col].map(json.dumps)
    final_df.to_csv(base_dir/'final_horizon_runs.csv',index=False,float_format='%.17g')
    # Re-read the consolidated run-level data to obtain the plotted means.
    final_csv=pd.read_csv(base_dir/'final_horizon_runs.csv')
    for row in rows:
        values=final_csv[final_csv.fixture==row['fixture']]
        row['Q_final'],row['Q_half95']=mean_interval(values.queries)
        row['Q_over_c']=row['Q_final']/row['c_dr']
        row['Q_over_dlogd']=row['Q_final']/(row['d']*np.log2(row['d']))
    data=pd.DataFrame(rows).sort_values('d');data.to_csv(base_dir/'final_summary.csv',index=False,float_format='%.17g')
    apply_publication_style(FigureStyle())
    fig,axes=create_subplots(1,2,figsize=(5.5,2.80))
    fig.subplots_adjust(left=.105,right=.985,bottom=.35,top=.88,wspace=.35)
    ax=axes[0]
    ax.errorbar(data.d,data.Q_final,yerr=data.Q_half95,color=PALETTE['blue_main'],marker='o',mfc='white',ms=4,lw=1.7,label='Final horizon')
    ax.errorbar(data.d,data.Q_at_2m,yerr=data.Q_at_2m_half95,color=PALETTE['red_strong'],marker='s',mfc='white',ls='--',ms=4,lw=1.7,label=r'At $2\times10^6$')
    ax.plot(data.d,data.expected_query_bound,color=PALETTE['mid_gray'],ls=':',lw=.9,label=r'Bound on $\mathbb{E}Q_\infty$')
    ax.set_ylim(0,float(data.expected_query_bound.max())*1.12);ax.set_yticks([0,80,160,240]);ax.set_ylabel('Independence queries, $Q_T$')
    ax.set_title('(a) Counted queries',loc='left')
    ax=axes[1]
    ax.plot(data.d,data.Q_over_c,color=PALETTE['blue_main'],marker='o',mfc='white',lw=1.7,label=r'$Q_T/c_{d,r}$')
    ax.plot(data.d,data.Q_over_dlogd,color=PALETTE['teal'],marker='s',mfc='white',ls='--',lw=1.7,label=r'$Q_T/(d\log_2 d)$')
    ax.set_ylim(0,2.05);ax.set_yticks([0,.5,1,1.5,2]);ax.set_ylabel('Final normalized query count');ax.set_title('(b) Normalizations',loc='left')
    for ax in axes:
        ax.set_xlim(6.5,33.5);ax.xaxis.set_major_locator(FixedLocator([8,16,24,32]));ax.set_xlabel('Elements, $d$ (rank $d/2$)')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='lower left',bbox_to_anchor=(.10,.01),borderaxespad=0,ncol=1,labelspacing=.2)
    h,l=axes[1].get_legend_handles_labels();fig.legend(h,l,loc='lower left',bbox_to_anchor=(.61,.04),borderaxespad=0,ncol=1,labelspacing=.4)
    outputs=finalize_figure(fig,ROOT/'figures/query_scaling',formats=['pdf','png'])
    lines=[r'\begin{table}[htbp]',r'\centering\small',r'\caption{Balanced-rank Full-Order study (16 seeds per dimension). The predeclared completion rule extends the same $d\ge16$ streams to $5\times10^6$. Counts at an unfinished ordering are not stabilization. Final query counts have zero within-dimension dispersion.}\label{tab:query-scaling}',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{@{}rrrrrrr@{}}',r'\toprule',r'& & \multicolumn{2}{c}{Completed} & & & \\',r'\cmidrule(lr){3-4}',r'$d$ & Final $T$ & At $2\!\times\!10^6$ & Final & $Q_T$ & $Q_T/c_{d,r}$ & $Q_T/(d\log_2 d)$ \\',r'\midrule']
    for x in rows:
        T=fr"${x['horizon']//1000000}\!\times\!10^6$"
        lines.append(f"{x['d']} & {T} & {x['completed_at_2m']}/{x['n']} & {x['completed_final']}/{x['n']} & {x['Q_final']:.0f} & {x['Q_over_c']:.3f} & {x['Q_over_dlogd']:.3f} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}'];(base_dir/'scaling_table.tex').write_text('\n'.join(lines)+'\n')
    total_final=int(data.completed_final.sum());total=int(data.n.sum());initial_censor=int(data.active_ordering_at_2m.sum())
    (base_dir/'numbers.tex').write_text(f"\\newcommand{{\\ScalingComplete}}{{{total_final}}}\n\\newcommand{{\\ScalingRuns}}{{{total}}}\n\\newcommand{{\\ScalingInitiallyOrdering}}{{{initial_censor}}}\n")
    write_json(ROOT/'figures/query_scaling_manifest.json',dict(timestamp=now(),inputs={str(p.relative_to(ROOT)):sha256(p) for p in [base_dir/'runs.csv',ext_dir/'runs.csv',base_dir/'final_horizon_runs.csv']},outputs={str(p.relative_to(ROOT)):sha256(p) for p in outputs},plot_source_sha256=sha256(Path(__file__)),style_source_sha256=sha256(ROOT/'code/figure_style.py')))
    print(data.to_string(index=False))
if __name__=='__main__':main()
