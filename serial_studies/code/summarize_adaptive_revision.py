"""Audit complete records, then generate all V148 numerical summaries."""
from __future__ import annotations
import argparse,itertools,json,math
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t as student
from experiment_common import ROOT,independent,benchmark,now,sha256
from run_adaptive_revision import collect


def stats(values):
    a=np.asarray(values,float);n=len(a);mean=float(a.mean());hw=float(student.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n)) if n>1 else 0.
    q=np.quantile(a,[.1,.5,.9]);return dict(mean=mean,hw95=hw,n=n,q10=float(q[0]),q50=float(q[1]),q90=float(q[2]))

def wilson(k,n):
    z=1.959963984540054;ph=k/n;den=1+z*z/n;mid=(ph+z*z/(2*n))/den;hw=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return mid-hw,mid+hw

def audit(config,directory,df):
    fixtures={f['name']:f for f in config['fixtures']};T=config['horizon'];rows=0;queries_checked=0;structures=0
    for fixture,f in fixtures.items():
        bench=benchmark(f);assert abs(bench['C_star']-config['benchmarks'][fixture]['C_star'])<1e-10
        allbases=[B for B in itertools.combinations(range(f['d']),f['r']) if independent(f,B)]
        rewards=[sum(f['mu'][i] for i in B) for B in allbases];best=max(rewards)
        assert abs(best-bench['optimal_reward'])<1e-12
        B=allbases[int(np.argmax(rewards))]
        independent_C=0.
        for i in range(f['d']):
            if i in B:continue
            replacements=[j for j in B if tuple(sorted([x for x in B if x!=j]+[i])) in allbases]
            m=min(f['mu'][j] for j in replacements);p=f['mu'][i]
            independent_C+=(m-p)/(p*np.log(p/m)+(1-p)*np.log((1-p)/(1-m)))
        assert abs(independent_C-bench['C_star'])<1e-9
    for (fixture,seed,policy),group in df.groupby(['fixture','seed','policy']):
        g=group.sort_values('t');f=fixtures[fixture];d,r=f['d'],f['r'];bench=config['benchmarks'][fixture]
        assert len(g)==len(config['checkpoints']) and g.t.tolist()==config['checkpoints']
        assert (g.queries.diff().dropna()>=0).all() and (g.regret.diff().dropna()>=-1e-7).all()
        for _,x in g.iterrows():
            N=np.array(json.loads(x.N));S=np.array(json.loads(x.S));assert N.sum()==r*x.t and np.all(S<=N)
            if policy!='full':
                nr=np.zeros(d,np.int64);regret=0.;actions=json.loads(x.action_counts)
                for mask,n in actions:
                    a=[i for i in range(d) if mask>>i&1];assert len(a)==r and independent(f,a)
                    nr[a]+=n;regret+=n*(bench['optimal_reward']-sum(f['mu'][i] for i in a))
                assert np.array_equal(nr,N)
                assert abs(regret-x.regret)<1e-7*max(1.,x.regret)
                phases=np.array(json.loads(x.stage_rounds));phaseR=np.array(json.loads(x.stage_regret));assert phases.sum()==x.t
                assert abs(phaseR.sum()-x.regret)<1e-7*max(1.,x.regret)
            rows+=1
        key=f'{fixture}_s{seed:04d}_{policy}';events=[json.loads(l) for l in (directory/'raw'/(key+'.events.jsonl')).read_text().splitlines()]
        if policy not in ['klosm','greedy','maub','full']:
            lastq=0;inside=False;h=int(g.h0.iloc[0]);K=int(g.K.iloc[0])
            for event in events:
                kind=event['event']
                if kind=='oracle':
                    if inside:raise AssertionError('Oracle inside repair')
                    continue
                if kind in ['initial','prefix_build','certificate_build']:
                    if kind=='initial' and h>0 and not policy.startswith('boot'):lastq=event['queries'];continue
                    cost=event['queries']-lastq;assert 0<=cost<=bench['c_dr'],(key,kind,cost);lastq=event['queries'];structures+=1
                if kind=='prefix_complete':
                    bound=K*bench['c_dr'] if policy.startswith('boot') else d*h
                    assert event['queries']<=bound;lastq=event['queries']
                if kind=='repair_start':inside=True;repair_q=event['queries']
                if kind in ['repair_complete','fallback_start']:
                    assert event['queries']==repair_q
                    if kind=='repair_complete':inside=False
            queries_checked+=1
        if policy in ['klosm','greedy']:
            assert (g.queries>=r*g.t).all() and (g.queries<=d*g.t).all()
    result=dict(completed_utc=now(),checkpoint_records=rows,certificate_policy_runs_audited=queries_checked,build_costs_audited=structures,
        every_action_count_feasible=True,all_global_count_and_regret_identities=True,all_benchmarks_independently_enumerated=True,
        no_oracle_in_repair=True,configuration_sha256=sha256(ROOT/'configs'/f'adaptive_{config["file_key"]}.json'))
    (directory/'validation.json').write_text(json.dumps(result,indent=2)+'\n')

def summarize(study):
    path=ROOT/f'configs/adaptive_{study}.json';config=json.loads(path.read_text());config['file_key']=study
    directory=ROOT/f'results/adaptive_{study}';df=collect(config,directory);audit(config,directory,df)
    df['rho_R']=df.regret/(df.C_star*np.log(np.maximum(df.t,2)))
    active=df.phase.isin(['uniform','target','fallback','ordering']);df['active_repair']=active.astype(int)
    df['correct_learning']=((df.certificate_correct==1)&df.phase.isin(['learning','cover'])).astype(int)
    metrics=['regret','rho_R','queries','active_repair','correct_learning']
    rows=[]
    for (f,p,t),g in df.groupby(['fixture','policy','t']):
        row=dict(fixture=f,policy=p,t=t)
        for k in metrics:
            for suffix,v in stats(g[k]).items():row[k+'_'+suffix]=v
        row['active_count']=int(g.active_repair.sum());row['correct_learning_count']=int(g.correct_learning.sum());row['runs']=len(g)
        for label,k in [('active_repair',row['active_count']),('correct_learning',row['correct_learning_count'])]:
            lo,hi=wilson(k,len(g));row[label+'_wilson_low']=lo;row[label+'_wilson_high']=hi
        rows.append(row)
    per=pd.DataFrame(rows);per.to_csv(directory/'summary_by_fixture.csv',index=False)
    # Equal-weight fixture averages within each seed form independent replicas.
    seedmeans=df.groupby(['policy','t','seed'])[metrics].mean().reset_index();agg=[]
    for (p,t),g in seedmeans.groupby(['policy','t']):
        row=dict(policy=p,t=t)
        for k in metrics:
            for suffix,v in stats(g[k]).items():row[k+'_'+suffix]=v
        row['fixture_count']=len(config['fixtures']);row['seed_replicates']=len(g)
        raw=df[(df.policy==p)&(df.t==t)]
        row['active_count']=int(raw.active_repair.sum());row['correct_learning_count']=int(raw.correct_learning.sum());row['run_count']=len(raw)
        agg.append(row)
    ag=pd.DataFrame(agg);ag.to_csv(directory/'summary_aggregate.csv',index=False);seedmeans.to_csv(directory/'seed_averages.csv',index=False)
    final=df[df.t==config['horizon']];pairs=[]
    comparators=['ecr','target','warm','boot','klosm','maub','greedy']
    for candidate in ['target','warm_target','boot_target']:
        for reference in comparators:
            if candidate==reference or candidate not in set(df.policy) or reference not in set(df.policy):continue
            for fixture,part in [('aggregate',final)]+list(final.groupby('fixture')):
                values=part.groupby(['policy','seed'])[['regret','rho_R','queries']].mean().reset_index()
                a=values[values.policy==candidate].set_index('seed');b=values[values.policy==reference].set_index('seed');assert a.index.equals(b.index)
                row=dict(fixture=fixture,candidate=candidate,reference=reference)
                for metric in ['regret','rho_R','queries']:
                    for suffix,value in stats(a[metric]-b[metric]).items():row[metric+'_difference_'+suffix]=value
                    row[metric+'_ratio_of_means']=a[metric].mean()/b[metric].mean()
                pairs.append(row)
    pd.DataFrame(pairs).to_csv(directory/'paired_differences.csv',index=False)
    # Stage decomposition uses run-specific benchmarks before averaging.
    phase_rows=[]
    for _,x in final.iterrows():
        if x.policy=='full':continue
        counts=json.loads(x.stage_rounds);regrets=json.loads(x.stage_regret)
        components={'prefix':[0],'learning':[1,2],'repair':[3,4,5],'baseline':[6,7]}
        for name,indices in components.items():
            rr=sum(regrets[j] for j in indices)
            phase_rows.append(dict(fixture=x.fixture,seed=x.seed,policy=x.policy,component=name,rounds=sum(counts[j] for j in indices),regret=rr,rho_R=rr/(x.C_star*np.log(x.t))))
    phase=pd.DataFrame(phase_rows);phase.to_csv(directory/'phase_runs.csv',index=False)
    if len(phase):phase.groupby(['policy','component'])[['rounds','regret','rho_R']].mean().reset_index().to_csv(directory/'phase_summary.csv',index=False)
    # Distributions are run-level, not conditional on finishing a repair.
    quant=[]
    for fixture,g in [('aggregate',final)]+list(final.groupby('fixture')):
        for policy,z in g.groupby('policy'):
            row=dict(fixture=fixture,policy=policy)
            for k in ['queries','regret','rho_R']:
                for q,v in zip([.1,.5,.9,.95,.99],np.quantile(z[k],[.1,.5,.9,.95,.99])):row[k+f'_q{int(q*100)}']=v
            quant.append(row)
    pd.DataFrame(quant).to_csv(directory/'final_quantiles.csv',index=False)
    if study=='gap':
        done=[]
        for f in config['fixtures']:
            z=final[(final.fixture==f['name'])&(final.policy=='full')]
            n=len(z);k=int((z.first_completion>=0).sum());lo,hi=wilson(k,n)
            times=z.first_completion.to_numpy();median=float(np.sort(times[times>=0])[(n-1)//2]) if k>=n/2 else None
            done.append(dict(fixture=f['name'],delta=f['delta'],decision_gap=f['decision_gap'],completed=k,n=n,lower=lo,upper=hi,
                first_completion_median=median,administrative_horizon=config['horizon'],active_ordering=int((z.phase=='ordering').sum())))
        pd.DataFrame(done).to_csv(directory/'completion.csv',index=False)
    print(study,ag[ag.t==config['horizon']][['policy','rho_R_mean','rho_R_hw95','queries_mean','active_count','correct_learning_count']].to_string(index=False))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',choices=['held_out','legacy','gap'],required=True);x=a.parse_args();summarize(x.study)
