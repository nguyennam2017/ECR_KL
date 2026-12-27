"""Validate expected records and regenerate every reported new numerical result."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from experiment_common import ROOT,write_json,sha256,now

ARRAY_COLUMNS=['basis','partner','sigma','N','S','n','s','ordering_s']

def mean_interval(x):
    x=np.asarray(x,dtype=float);n=len(x)
    if n<2:raise ValueError('Student intervals require at least two runs')
    mean=float(np.mean(x));half=float(student_t.ppf(.975,n-1)*np.std(x,ddof=1)/np.sqrt(n))
    return mean,half

def wilson(k,n):
    z=1.959963984540054;den=1+z*z/n
    center=(k/n+z*z/(2*n))/den
    half=z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/den
    return max(0.,center-half),min(1.,center+half)

def read_study(config_path:Path,directory:Path):
    cfg=json.loads(config_path.read_text());records=[];all_events=[];validation=[]
    keys=set()
    for fixture in cfg['fixtures']:
        f=fixture['name'];bm=cfg['benchmarks'][f]
        for seed in cfg['seeds']:
            for policy in cfg['policies']:
                key=f'{f}_s{seed:04d}_{policy}'
                path=directory/'raw'/(key+'.jsonl')
                if not path.exists():raise ValueError(f'Missing seed: {path}')
                rows=[json.loads(x) for x in path.read_text().splitlines()]
                expected=cfg['checkpoints']
                if [x['t'] for x in rows]!=expected:raise ValueError(f'Missing/duplicate checkpoints: {key}')
                prevN=np.zeros(fixture['d'],dtype=int);prevQ=0
                for row in rows:
                    ident=(f,seed,policy,row['t'])
                    if ident in keys:raise ValueError(f'Duplicate {ident}')
                    keys.add(ident)
                    N=np.asarray(row['N']);S=np.asarray(row['S'])
                    assert np.all(N>=prevN) and np.all(S>=0) and np.all(S<=N)
                    assert N.sum()==fixture['r']*row['t']
                    reconstructed=row['t']*bm['optimal_reward']-np.dot(N,fixture['mu'])
                    assert abs(reconstructed-row['regret'])<1e-5,(key,row['t'],reconstructed,row['regret'])
                    assert row['queries']>=prevQ and row['all_actions_feasible']
                    prevN=N;prevQ=row['queries']
                    row.update(fixture=f,seed=seed,policy=policy,d=fixture['d'],r=fixture['r'],C_star=bm['C_star'],c_dr=bm['c_dr'],expected_query_bound=bm['expected_query_bound'])
                    row['rho_R']=row['regret']/(bm['C_star']*math.log(row['t'])) if row['t']>1 else math.nan
                    row['rho_Q']=row['queries']/bm['c_dr']
                    row['completed_correct']=int(policy=='full' and row['ordering_completed']>=1 and row['phase']=='learning' and row['certificate_correct']==1)
                    for arm in bm['outside']:
                        row[f"rho_i_{arm['i']}"]=N[arm['i']]*arm['I']/math.log(row['t']) if row['t']>1 else math.nan
                    records.append(row)
                if policy=='full':
                    events=[json.loads(x) for x in (directory/'raw'/(key+'.events.jsonl')).read_text().splitlines()]
                    oracle_events=[e for e in events if e['event']=='oracle']
                    assert len(oracle_events)==rows[-1]['queries']
                    builds=[e for e in events if e['event'] in ('initial_build','build')]
                    assert len(builds)==rows[-1]['builds']
                    for event in oracle_events:assert any(event['t']==e['t'] for e in builds)
                    for e in builds:
                        cost=sum(o['t']==e['t'] for o in oracle_events)
                        assert cost<=bm['c_dr']
                    completes=[e for e in events if e['event']=='ordering_complete']
                    assert len(completes)==rows[-1]['ordering_completed']
                    for e in completes:assert e['t']-e['ordering_start']==(fixture['d']-fixture['r']+1)*e['cycles']
                    for event in events:all_events.append(dict(fixture=f,seed=seed,policy=policy,**event))
                validation.append(dict(fixture=f,seed=seed,policy=policy,checkpoints=len(rows),all_actions_feasible=True,count_identity_verified=True,oracle_logs_verified=(policy=='full')))
    expected_total=len(cfg['fixtures'])*len(cfg['seeds'])*len(cfg['policies'])*len(cfg['checkpoints'])
    assert len(records)==expected_total
    df=pd.DataFrame(records)
    csvdf=df.copy()
    for col in ARRAY_COLUMNS:csvdf[col]=csvdf[col].map(json.dumps)
    csvdf.to_csv(directory/'runs.csv',index=False,float_format='%.17g')
    pd.DataFrame(all_events).to_csv(directory/'events.csv',index=False)
    # Mandatory gate: re-read the run-level CSV and compute summaries ONLY from it.
    df=pd.read_csv(directory/'runs.csv')
    for col in ARRAY_COLUMNS:df[col]=df[col].map(json.loads)
    summaries=[];paired=[];completion=[]
    metrics=['regret','queries','rho_R','rho_Q']+[c for c in df if c.startswith('rho_i_')]
    for (fixture,policy,T),group in df.groupby(['fixture','policy','t'],sort=True):
        for metric in metrics:
            x=group[metric].dropna()
            if len(x)==0:continue
            mean,half=mean_interval(x)
            summaries.append(dict(fixture=fixture,policy=policy,t=int(T),metric=metric,n=len(x),mean=mean,half95=half,low95=mean-half,high95=mean+half,q10=float(x.quantile(.1)),q50=float(x.quantile(.5)),q90=float(x.quantile(.9))))
        if policy=='full':
            k=int(group['completed_correct'].sum());lo,hi=wilson(k,len(group))
            completion.append(dict(fixture=fixture,t=int(T),n=len(group),completed_correct=k,wilson_low=lo,wilson_high=hi,first_ordering_completed=int((group.first_completion>=0).sum()),active_ordering=int((group.phase=='ordering').sum()),certificate_correct=int((group.certificate_correct==1).sum()),no_ordering_yet=int((group.ordering_started==0).sum())))
    if set(df.policy)=={'full','greedy'}:
        for (fixture,T),g in df.groupby(['fixture','t']):
            full=g[g.policy=='full'].set_index('seed');greedy=g[g.policy=='greedy'].set_index('seed')
            assert set(full.index)==set(greedy.index)==set(cfg['seeds'])
            for metric in ['regret','queries','rho_R']:
                delta=(full[metric]-greedy[metric]).dropna()
                if len(delta)==0:continue
                mean,half=mean_interval(delta)
                paired.append(dict(fixture=fixture,t=int(T),metric=metric,n=len(delta),mean=mean,half95=half,low95=mean-half,high95=mean+half))
    summary=pd.DataFrame(summaries);summary.to_csv(directory/'summary.csv',index=False,float_format='%.17g')
    pd.DataFrame(completion).to_csv(directory/'completion.csv',index=False,float_format='%.17g')
    if paired:pd.DataFrame(paired).to_csv(directory/'paired.csv',index=False,float_format='%.17g')
    # Administrative right-censoring applies to FIRST ordering completion, not
    # unknowable permanent stabilization. Last observed rebuild stays descriptive.
    final=df[df.t==cfg['horizon']];survival=[];last=[]
    for f in cfg['fixtures']:
        rows=final[(final.fixture==f['name'])&(final.policy=='full')]
        if len(rows)!=len(cfg['seeds']):raise ValueError('Incomplete final seeds')
        for _,row in rows.iterrows():
            event=int(row.first_completion>=0)
            survival.append(dict(fixture=f['name'],seed=int(row.seed),time=int(row.first_completion) if event else cfg['horizon'],event=event,censoring='none' if event else 'administrative'))
        k=int(rows.completed_correct.sum());lo,hi=wilson(k,len(rows))
        q=rows.queries
        last.append(dict(fixture=f['name'],horizon=cfg['horizon'],n=len(rows),completed_correct=k,wilson_low=lo,wilson_high=hi,
                         observed_last_rebuild_min=int(rows.last_rebuild.min()),observed_last_rebuild_median=float(rows.last_rebuild.median()),observed_last_rebuild_max=int(rows.last_rebuild.max()),
                         Q_mean=float(q.mean()),Q_q10=float(q.quantile(.1)),Q_q50=float(q.quantile(.5)),Q_q90=float(q.quantile(.9)),
                         first_completion_median=float(rows.loc[rows.first_completion>=0,'first_completion'].median()) if (rows.first_completion>=0).sum()>=len(rows)/2 else None))
    pd.DataFrame(survival).to_csv(directory/'first_ordering_times.csv',index=False)
    pd.DataFrame(last).to_csv(directory/'final_diagnostics.csv',index=False,float_format='%.17g')
    write_json(directory/'validation.json',dict(timestamp=now(),expected_records=expected_total,actual_records=len(df),missing=0,duplicate=0,checks=validation))
    write_json(directory/'analysis_manifest.json',dict(timestamp=now(),config_sha256=sha256(config_path),analysis_source_sha256=sha256(Path(__file__)),inputs={'runs.csv':sha256(directory/'runs.csv')},outputs={p.name:sha256(p) for p in directory.glob('*.csv') if p.name!='runs.csv'}))
    return df,summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/full_order_end_to_end.json');p.add_argument('--results',default='results/full_order_end_to_end');a=p.parse_args()
    df,s=read_study(ROOT/a.config,ROOT/a.results);print(f'Validated {len(df)} checkpoint records and wrote {len(s)} summary rows.')
