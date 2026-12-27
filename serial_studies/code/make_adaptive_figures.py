"""Publication figures and LaTeX tables recomputed from complete run records.

Uses the shared figures4papers style; no plotted values are typed in by hand.
Refuses missing/duplicate expected seeds before generating any confirmatory plot.
"""
from __future__ import annotations
import json,math
from pathlib import Path
import numpy as np,pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator,NullLocator,MaxNLocator
from figure_style import FigureStyle,PALETTE,apply_publication_style,create_subplots,finalize_figure
from experiment_common import ROOT,sha256,now
from summarize_adaptive_revision import summarize,stats,wilson

LABEL={'ecr':'Cold ECR-KL','target':'Cold + targeted','warm':'Warm + uniform','warm_target':'Warm + targeted',
       'boot':'Bootstrap + uniform','boot_target':'Bootstrap + targeted','klosm':'KL-OSM','maub':'MAUB','greedy':'KL-greedy'}
COL={'ecr':PALETTE['red_strong'],'target':PALETTE['red_strong'],'warm':PALETTE['green_3'],'warm_target':PALETTE['green_3'],
     'boot':PALETTE['teal'],'boot_target':PALETTE['teal'],'klosm':PALETTE['dark_gray'],'maub':PALETTE['mid_gray'],'greedy':PALETTE['neutral']}
MARK={'ecr':'X','target':'P','warm':'v','warm_target':'D','boot':'<','boot_target':'o','klosm':'s','maub':'^','greedy':'x'}
LINE={'ecr':':','target':'--','warm':'--','warm_target':'-.','boot':'--','boot_target':'-','klosm':':','maub':'--','greedy':'-.'}
PRIMARY=['boot_target','warm_target','klosm','maub']
OUT=ROOT/'figures';MAN=[]


def save(fig,name,inputs):
    paths=finalize_figure(fig,OUT/name,formats=['pdf','png'],dpi=300)
    MAN.append(dict(name=name,width_inches=5.5,height_inches=float(fig.get_figheight()),inputs=inputs,
        outputs={str(p.relative_to(ROOT)):sha256(p) for p in paths}))


def curve(ax,g,metric,p):
    g=g.sort_values('t');x=g.t.to_numpy();y=g[metric+'_mean'].to_numpy();hw=g[metric+'_hw95'].to_numpy()
    line,=ax.plot(x,y,color=COL[p],linestyle=LINE[p],marker=MARK[p],markerfacecolor='white',markeredgewidth=.95,
        linewidth=1.7,markersize=4.0,label=LABEL[p])
    ax.fill_between(x,y-hw,y+hw,color=COL[p],alpha=.12,linewidth=0)
    return line


def logtime(ax):
    ax.set_xscale('log');ax.set_xlim(1900,1.1e6);ax.set_xticks([1e4,1e5,1e6]);ax.xaxis.set_minor_locator(NullLocator());ax.set_xlabel('Round $T$')


def main_figure(agg):
    fig,axes=create_subplots(1,2,figsize=(5.5,2.65));handles=[];upper=0.
    for p in PRIMARY:
        g=agg[(agg.policy==p)&(agg.t>=2048)]
        handles.append(curve(axes[0],g,'rho_R',p));curve(axes[1],g,'queries',p)
        upper=max(upper,float((g.rho_R_mean+g.rho_R_hw95).max()))
    ax=axes[0];ax.axhline(1,color=PALETTE['mid_gray'],linestyle=(0,(1,2)),linewidth=.8,zorder=0)
    ax.set_ylim(0,max(2.,math.ceil(upper*1.15)));ax.yaxis.set_major_locator(MaxNLocator(5));ax.set_ylabel(r'Mean $R(T)/(C^\star\log T)$');ax.set_title('(a) Normalized regret',loc='left')
    axes[1].set_yscale('log');axes[1].set_ylim(50,1e7);axes[1].set_yticks([1e2,1e3,1e4,1e5,1e6,1e7]);axes[1].yaxis.set_minor_locator(NullLocator());axes[1].set_ylabel('Mean independence queries');axes[1].set_title('(b) Counted queries',loc='left')
    for ax in axes:logtime(ax)
    fig.legend(handles,[LABEL[p] for p in PRIMARY],loc='upper center',bbox_to_anchor=(.52,1.005),ncol=2,columnspacing=1.7)
    fig.subplots_adjust(left=.10,right=.985,bottom=.19,top=.765,wspace=.48)
    save(fig,'adaptive_main',['results/adaptive_held_out/runs.csv'])


def all_fixtures(per):
    names=[f'{fam}_hold_{width}' for width in ['wide','narrow'] for fam in ['uniform','partition','graphic']]
    fig,axes=create_subplots(2,3,figsize=(5.5,4.9));handles=[]
    for ax,f in zip(axes,names):
        upper=0.
        for p in PRIMARY:
            g=per[(per.fixture==f)&(per.policy==p)&(per.t>=2048)]
            h=curve(ax,g,'rho_R',p)
            if ax is axes[0]:handles.append(h)
            upper=max(upper,float((g.rho_R_mean+g.rho_R_hw95).max()))
        ax.axhline(1,color=PALETTE['mid_gray'],linestyle=(0,(1,2)),linewidth=.8,zorder=0)
        ax.set_ylim(0,max(2.,math.ceil(upper*1.12)));ax.yaxis.set_major_locator(MaxNLocator(4));logtime(ax)
        fam,_,width=f.split('_');ax.set_title(f'{fam.capitalize()} / {width}',fontsize=8.6,loc='left')
    for ax in [axes[0],axes[3]]:ax.set_ylabel(r'$R(T)/(C^\star\log T)$')
    fig.legend(handles,[LABEL[p] for p in PRIMARY],loc='upper center',bbox_to_anchor=(.52,1.0),ncol=2,columnspacing=1.8)
    fig.subplots_adjust(left=.09,right=.985,bottom=.10,top=.85,wspace=.36,hspace=.55)
    save(fig,'adaptive_all_fixtures',['results/adaptive_held_out/runs.csv'])


def phase_figure(phase):
    fig,axes=create_subplots(1,2,figsize=(5.5,2.9))
    components=['prefix','learning','repair'];colors=[PALETTE['neutral'],PALETTE['blue_main'],PALETTE['red_strong']];hatches=['///','','xx']
    for ax,pols,title in zip(axes,[['ecr','target'],['warm','warm_target','boot','boot_target']],['(a) Cold initialization','(b) Finite prefixes']):
        left=np.zeros(len(pols));y=np.arange(len(pols))
        for c,color,hatch in zip(components,colors,hatches):
            values=np.array([float(phase[(phase.policy==p)&(phase.component==c)].rho_R.iloc[0]) for p in pols])
            ax.barh(y,values,left=left,height=.55,color=color,edgecolor='white',linewidth=.6,hatch=hatch);left+=values
        ax.set_yticks(y,[LABEL[p].replace('Cold ECR-KL','ECR-KL').replace('Cold + targeted','Targeted').replace('Bootstrap','Boot.') for p in pols]);ax.invert_yaxis()
        ax.set_xlim(0,float(left.max())*1.12);ax.xaxis.set_major_locator(MaxNLocator(4));ax.set_xlabel(r'Mean $R(T)/(C^\star\log T)$');ax.set_title(title,loc='left')
    handles=[Patch(facecolor=c,edgecolor=PALETTE['dark_gray'],linewidth=.5,hatch=h,label=n) for c,h,n in zip(colors,hatches,['Prefix','Learning / coverage','Repair'])]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.51,1.005),ncol=3,columnspacing=1.2)
    fig.subplots_adjust(left=.115,right=.99,bottom=.19,top=.77,wspace=.82)
    save(fig,'adaptive_phase_decomposition',['results/adaptive_held_out/runs.csv'])


def development_figure():
    c=json.loads((ROOT/'configs/adaptive_development.json').read_text());df=pd.read_csv(ROOT/'results/adaptive_development/runs.csv')
    if df.duplicated(['fixture','seed','policy','t']).any():raise RuntimeError('Duplicate development data')
    expected=len(c['fixtures'])*len(c['seeds'])*len(c['policies'])*len(c['checkpoints'])
    if len(df)!=expected:raise RuntimeError('Missing development seeds')
    df=df[df.t==c['horizon']].copy();df['rho_R']=df.regret/(df.C_star*np.log(df.t));df=df.groupby(['base_policy','policy','h0','K'])[['queries','rho_R']].mean().reset_index()
    fig,axes=create_subplots(figsize=(5.5,2.9));ax=axes[0];handles=[]
    for h,marker,line in zip([128,512,2048],['s','^','o'],[':', '--','-']):
        z=df[(df.base_policy=='boot_target')&(df.h0==h)].sort_values('K')
        q,=ax.plot(z.queries,z.rho_R,color=PALETTE['teal'],marker=marker,linestyle=line,markerfacecolor='white',label=f'Bootstrap, $h_0={h}$');handles.append(q)
    z=df[df.base_policy=='warm_target'].sort_values('h0')
    h,=ax.plot(z.queries,z.rho_R,color=PALETTE['green_3'],marker='D',linestyle='-.',markerfacecolor='white',label='KL-greedy prefix');handles.append(h)
    for _,x in z.iterrows():
        # Keep text off the descending prefix-cost curve at printed size.
        offset,align={128:((-4,7),'right'),512:((5,10),'left'),2048:((0,20),'center')}[int(x.h0)]
        ax.annotate(f'$h_0={int(x.h0)}$',(x.queries,x.rho_R),xytext=offset,textcoords='offset points',ha=align,fontsize=7.8)
    selection=json.loads((ROOT/'configs/adaptive_prefix_selection.json').read_text())
    for v in selection['selected'].values():ax.scatter([v['queries']],[v['rho_R']],s=85,facecolors='none',edgecolors=PALETTE['dark_gray'],linewidths=.8,zorder=4)
    ax.set_xscale('log');ax.set_yscale('log');ax.set_xlim(28,2.4e4);ax.set_ylim(1.5,65);ax.set_yticks([2,5,10,20,50]);ax.set_yticklabels(['2','5','10','20','50']);ax.yaxis.set_minor_locator(NullLocator());ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r'Mean independence queries at $T=2\!\times\!10^5$');ax.set_ylabel(r'Mean $R(T)/(C^\star\log T)$')
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,1.01),ncol=2,columnspacing=1.5)
    fig.subplots_adjust(left=.11,right=.985,bottom=.19,top=.76)
    save(fig,'adaptive_development',['results/adaptive_development/runs.csv','configs/adaptive_prefix_selection.json'])


def gap_figure():
    c=json.loads((ROOT/'configs/adaptive_gap.json').read_text());df=pd.read_csv(ROOT/'results/adaptive_gap/runs.csv');T=c['horizon'];final=df[df.t==T]
    per=pd.read_csv(ROOT/'results/adaptive_gap/summary_by_fixture.csv');fig,axes=create_subplots(1,2,figsize=(5.5,2.85));hs=[]
    palette=[PALETTE['blue_main'],PALETTE['blue_secondary'],PALETTE['violet'],PALETTE['red_strong']]
    for f,color,ls,m in zip(c['fixtures'],palette,['-','--','-.',':'],['o','s','D','^']):
        z=final[(final.fixture==f['name'])&(final.policy=='full')];times=z.first_completion.to_numpy();events=sorted(set(times[times>=0].tolist()))
        x=np.array([2000]+events+[T],float);y=np.array([np.mean((times>=0)&(times<=t)) for t in x]);line,=axes[0].step(x,y,where='post',color=color,linestyle=ls,linewidth=1.7,label=fr'$\delta={f["delta"]:.2f}$')
        axes[0].plot([T],[y[-1]],marker=m,color=color,markerfacecolor='white',markersize=4,clip_on=False);hs.append(line)
    axes[0].set_xscale('log');axes[0].set_xlim(1900,1.15*T);axes[0].set_ylim(-.04,1.06);axes[0].set_yticks([0,.5,1]);axes[0].set_xticks([1e4,1e5,1e6]);axes[0].xaxis.set_minor_locator(NullLocator());axes[0].set_xlabel('Round $T$');axes[0].set_ylabel('First-ordering completion');axes[0].set_title('(a) Full-Order completion',loc='left')
    h2=[]
    for p,label,color,ls,m in [('full','Full-Order',PALETTE['blue_main'],'-','s'),('warm_target','Warm + targeted',PALETTE['green_3'],'-.','D'),('boot_target','Bootstrap + targeted',PALETTE['teal'],'--','o')]:
        x=[];y=[];err=[]
        for f in c['fixtures']:
            z=per[(per.fixture==f['name'])&(per.policy==p)&(per.t==T)].iloc[0];x.append(1/f['delta']**2);y.append(z.regret_mean);err.append(z.regret_hw95)
        line=axes[1].errorbar(x,y,yerr=err,color=color,linestyle=ls,marker=m,markerfacecolor='white',linewidth=1.7,capsize=2,elinewidth=.8,label=label);h2.append(line)
    axes[1].set_xscale('log');axes[1].set_yscale('log');axes[1].set_xlim(120,13500);axes[1].set_ylim(100,1.3e6);axes[1].set_xticks([1e2,1e3,1e4]);axes[1].set_yticks([1e2,1e3,1e4,1e5,1e6]);axes[1].xaxis.set_minor_locator(NullLocator());axes[1].yaxis.set_minor_locator(NullLocator());axes[1].set_xlabel(r'Inverse ordering gap $\delta^{-2}$');axes[1].set_ylabel(r'Mean regret at $T=10^6$');axes[1].set_title('(b) Regret at a fixed horizon',loc='left')
    fig.legend(hs,[h.get_label() for h in hs],loc='upper left',bbox_to_anchor=(.075,1.015),ncol=2,columnspacing=.7)
    fig.legend(h2,[h.get_label() for h in h2],loc='upper right',bbox_to_anchor=(.99,1.015),ncol=1,labelspacing=.25)
    fig.subplots_adjust(left=.105,right=.985,bottom=.185,top=.74,wspace=.50)
    save(fig,'adaptive_ordering_gap',['results/adaptive_gap/runs.csv'])


def number(v,dec=None):
    if abs(v)>=1e6:return f'{v/1e6:.2f}\\!\\times\\!10^6'
    if abs(v)>=1e4:return f'{v:,.0f}'.replace(',',r'\,')
    if dec is None:dec=2 if abs(v)<10 else 1
    return f'{v:,.{dec}f}'.replace(',',r'\,')

def pm(mean,hw):return '$'+number(mean)+r'\pm '+number(hw)+'$'

def table_env(caption,label,columns,header,body,small=True):
    return '\n'.join([r'\begin{table}[htbp]',r'\centering',r'\caption{'+caption+'}'+r'\label{'+label+'}',r'\small' if small else '',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{'+columns+'}',r'\toprule',header+r'\\',r'\midrule',*body,r'\bottomrule',r'\end{tabular}',r'\end{table}',''])


def make_tables(agg,per):
    dest=ROOT/'results/adaptive_held_out';config=json.loads((ROOT/'configs/adaptive_held_out.json').read_text());T=config['horizon'];final=agg[agg.t==T];sel=json.loads((ROOT/'configs/adaptive_prefix_selection.json').read_text());macros={}
    def macro(name,val):macros[name]=str(val)
    macro('AdaptiveWarmH',int(sel['selected']['warm_target']['h0']));macro('AdaptiveBootK',int(sel['selected']['boot_target']['K']));macro('AdaptiveRuns',len(config['fixtures'])*len(config['seeds']))
    macro('AdaptiveBootBound',int(sel['selected']['boot_target']['K'])*config['benchmarks'][config['fixtures'][0]['name']]['c_dr'])
    for p,tag in [('boot_target','Boot'),('warm_target','Warm'),('klosm','OSM'),('maub','MAUB'),('ecr','Cold'),('target','Target')]:
        z=final[final.policy==p].iloc[0]
        for name,v in [('Rho',z.rho_R_mean),('Regret',z.regret_mean),('Queries',z.queries_mean)]:macro('Adaptive'+tag+name,number(v))
        macro('Adaptive'+tag+'Correct',int(z.correct_learning_count));macro('Adaptive'+tag+'Active',int(z.active_count))
    def rows(policies):
        out=[]
        for p in policies:
            z=final[final.policy==p].iloc[0];active='--' if p in ['klosm','maub','greedy'] else f'{int(z.active_count)}/{int(z.run_count)}'
            out.append(f'{LABEL[p]} & '+pm(z.rho_R_mean,z.rho_R_hw95)+' & $'+number(z.queries_mean)+'$ & '+active+r' \\')
        return out
    mainpol=['ecr','target','warm_target','boot_target','greedy','klosm','maub']
    caption=r'Held-out results at $T=10^6$. Each mean averages six fixed instances and 32 seeds per instance. Intervals for normalized regret use 32 independent seed-level averages; repair counts include all 192 runs. Query uncertainty and the full ablation appear in Appendix~\ref{app:exp-adaptive}.'
    header=r'Policy & Mean $R/(C^\star\log T)$ & Mean $Q_T$ & Active repair'
    (dest/'main_table.tex').write_text(table_env(caption,'tab:adaptive-main','lrrr',header,rows(mainpol)))
    (dest/'ablation_table.tex').write_text(table_env(r'Complete initialization--refinement ablation on the held-out set. All prefix costs are charged; no active repair is excluded.','tab:adaptive-ablation','lrrr',header,rows(['ecr','target','warm','warm_target','boot','boot_target','klosm','maub','greedy'])))
    # Per-instance outcomes separate generalization across means from seed variation.
    body=[]
    for f in config['fixtures']:
        fam,_,width=f['name'].split('_');shown=False
        for p in PRIMARY:
            z=per[(per.fixture==f['name'])&(per.policy==p)&(per.t==T)].iloc[0]
            name=f'{fam.capitalize()}, {width}' if not shown else '';shown=True
            correct='--' if p in ['klosm','maub'] else f'{int(z.correct_learning_count)}/{int(z.runs)}'
            active='--' if p in ['klosm','maub'] else f'{int(z.active_count)}/{int(z.runs)}'
            body.append(name+' & '+LABEL[p]+' & '+pm(z.rho_R_mean,z.rho_R_hw95)+' & $'+number(z.queries_mean)+'$ & '+correct+' & '+active+r' \\')
    (dest/'per_fixture_table.tex').write_text(table_env(r'All held-out instances, with 32-seed means and Student intervals. Correct denotes an evaluator-correct certificate outside a repair, not certified permanent stabilization.','tab:adaptive-fixtures','llrrrr',r'Instance & Policy & $R/(C^\star\log T)$ & $Q_T$ & Correct & Repair',body))
    # Exact reproducible family parameters; full precision remains in configuration.
    body=[]
    for f in config['fixtures']:
        fam,_,width=f['name'].split('_');vec='$('+','.join(f'{x:.4f}' for x in f['mu'])+')$'
        body.append(f'{fam.capitalize()}, {width} & {vec}'+r' \\')
    (dest/'instances_table.tex').write_text(table_env(r'Held-out mean vectors, rounded here to four decimals. Full-precision values and oracle specifications are frozen in the configuration files.','tab:adaptive-means','ll','Instance & Means in element order',body))
    # Selection ratios and the planned paired contrasts, with no independence assumption across paired policies.
    paired=pd.read_csv(dest/'paired_differences.csv');body=[]
    choices=[('target','ecr'),('warm_target','warm'),('boot_target','boot'),('boot_target','klosm'),('boot_target','maub'),('boot_target','greedy'),('warm_target','klosm'),('warm_target','maub')]
    for a,b in choices:
        z=paired[(paired.fixture=='aggregate')&(paired.candidate==a)&(paired.reference==b)].iloc[0]
        body.append(LABEL[a]+' $-$ '+LABEL[b]+' & '+pm(z.rho_R_difference_mean,z.rho_R_difference_hw95)+' & '+pm(z.queries_difference_mean,z.queries_difference_hw95)+r' \\')
    (dest/'paired_table.tex').write_text(table_env(r'Paired differences at $10^6$ over the 32 seed-level averages of six instances. Intervals are unadjusted 95\% Student intervals; negative values favor the first policy on the stated resource.','tab:adaptive-paired','lrr',r'Contrast & $\Delta[R/(C^\star\log T)]$ & $\Delta Q_T$',body))
    # Run-level quantiles retain tails across the fixed six-instance suite.
    q=pd.read_csv(dest/'final_quantiles.csv');body=[]
    for p in ['ecr','target','warm_target','boot_target','klosm','maub']:
        z=q[(q.fixture=='aggregate')&(q.policy==p)].iloc[0]
        body.append(LABEL[p]+' & '+ ' & '.join('$'+number(z[k])+'$' for k in ['queries_q10','queries_q50','queries_q90','rho_R_q50','rho_R_q90','rho_R_q99'])+r' \\')
    (dest/'quantiles_table.tex').write_text(table_env(r'Empirical run-level quantiles over all 192 held-out runs per policy. These are mixture summaries for the fixed suite, not population confidence bounds.','tab:adaptive-quantiles','lrrrrrr',r'Policy & $Q_{.10}$ & $Q_{.50}$ & $Q_{.90}$ & $\rho_{R,.50}$ & $\rho_{R,.90}$ & $\rho_{R,.99}$',body))
    # Legacy replays are explicitly exploratory, not mixed into held-out estimates.
    legacy=pd.read_csv(ROOT/'results/adaptive_legacy/summary_by_fixture.csv');body=[]
    for f in ['uniform','partition','graphic']:
        for p in ['warm_target','boot_target','klosm','maub']:
            z=legacy[(legacy.fixture==f)&(legacy.policy==p)&(legacy.t==T)].iloc[0]
            active='--' if p in ['klosm','maub'] else f'{int(z.active_count)}/{int(z.runs)}'
            body.append(f.capitalize()+' & '+LABEL[p]+' & '+pm(z.rho_R_mean,z.rho_R_hw95)+' & $'+number(z.queries_mean)+'$ & '+active+r' \\')
    (dest/'legacy_new_table.tex').write_text(table_env(r'New replays on the three previously inspected fixtures, using the original shared streams. These are exploratory checks, not held-out evidence; no distinct-basis-values guarantee for MAUB is invoked on these fixtures.','tab:adaptive-legacy','llrrr',r'Fixture & Policy & $R/(C^\star\log T)$ & $Q_T$ & Repair',body))
    z=legacy[(legacy.fixture=='partition')&(legacy.policy=='boot_target')&(legacy.t==T)].iloc[0]
    macro('LegacyPartitionBootRho',number(z.rho_R_mean))
    z=legacy[(legacy.fixture=='partition')&(legacy.policy=='maub')&(legacy.t==T)].iloc[0]
    macro('LegacyPartitionMAUBRho',number(z.rho_R_mean))
    legacy_runs=pd.read_csv(ROOT/'results/adaptive_legacy/runs.csv')
    fail=legacy_runs[(legacy_runs.fixture=='graphic')&(legacy_runs.policy=='boot_target')&(legacy_runs.t==T)&(legacy_runs.repairs_started>0)]
    macro('LegacyGraphicTriggered',len(fail))
    gap=pd.read_csv(ROOT/'results/adaptive_gap/completion.csv');body=[]
    for _,z in gap.iterrows():
        median='$>'+number(z.administrative_horizon)+'$' if pd.isna(z.first_completion_median) else '$'+number(z.first_completion_median,0)+'$'
        body.append(f'${z.delta:.2f}$ & {int(z.completed)}/{int(z.n)} & '+median+' & '+f'{int(z.active_ordering)}/{int(z.n)}'+r' \\')
    (dest/'gap_table.tex').write_text(table_env(r'First Full-Order completion with a fixed decision gap $0.15$. The median is administratively censored when fewer than half the runs finish; no completed-only mean is reported.','tab:adaptive-gap','rrrr',r'Ordering gap $\delta$ & Completed & Median completion & Active at $10^6$',body))
    # Additional central numerical contrasts used by prose and report.
    for a,tag in [('boot_target','Boot'),('warm_target','Warm')]:
        z=paired[(paired.fixture=='aggregate')&(paired.candidate==a)&(paired.reference=='klosm')].iloc[0]
        macro('Adaptive'+tag+'RegretToOSM',number(z.regret_ratio_of_means))
        macro('Adaptive'+tag+'QueryReductionOSM',number(1/z.queries_ratio_of_means,0))
    (dest/'numbers.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items())+'\n')
    (dest/'prose_numbers.json').write_text(json.dumps(macros,indent=2)+'\n')


def main():
    # Each call reloads and checks raw records; stale manually edited summary CSVs are not inputs.
    for study in ['held_out','legacy','gap']:summarize(study)
    apply_publication_style(FigureStyle(font_size=8.4,axes_linewidth=.8))
    agg=pd.read_csv(ROOT/'results/adaptive_held_out/summary_aggregate.csv');per=pd.read_csv(ROOT/'results/adaptive_held_out/summary_by_fixture.csv');phase=pd.read_csv(ROOT/'results/adaptive_held_out/phase_summary.csv')
    main_figure(agg);all_fixtures(per);phase_figure(phase);development_figure();gap_figure();make_tables(agg,per)
    manifest=dict(created_utc=now(),figures=MAN,style_source_sha256=sha256(ROOT/'code/figure_style.py'),generator_sha256=sha256(Path(__file__)))
    (OUT/'adaptive_figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Generated',len(MAN),'new figures, PDF + PNG; all tables from run records.')
if __name__=='__main__':main()
