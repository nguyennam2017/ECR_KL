"""Audit every frozen V149 run and regenerate numerical summaries.

No exhaustive 2**32 truth table is constructed. Exact subset-value distinctness
is certified from integer mean numerators. Graphic optima are checked by Prim,
not by the simulator's weight-sorted greedy implementation.
"""
from __future__ import annotations
import argparse,heapq,itertools,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from experiment_common import ROOT,independent,sha256,now
from run_adaptive_revision import collect
from summarize_adaptive_revision import stats,wilson

DIRECTORY=ROOT/'results/stress_robustness'
CONFIG=ROOT/'configs/stress_robustness.json'
ACTIVE={'target','uniform','fallback'}

def independent_benchmark(f):
    d,r=f['d'],f['r'];mu=np.array(f['mu']);subset_certificate=[]
    for i,(x,n) in enumerate(zip(mu,f['mean_numerators_base2_52'])):
        assert x.as_integer_ratio()[0]*2**52 == n*x.as_integer_ratio()[1]
        assert n%(1<<34)==(1<<i)
    assert d<=32 and (1<<d)-1 < (1<<34)
    if f['type']==1:
        groups=defaultdict(list)
        for i,g in enumerate(f['groups']):groups[g].append(i)
        B=sorted(max(a,key=lambda i:mu[i]) for a in groups.values())
        K={i:[next(j for j in B if f['groups'][j]==f['groups'][i])] for i in range(d) if i not in B}
        # All bases are directly generated from the Cartesian product of blocks.
        nums=f['mean_numerators_base2_52'];values=[sum(nums[i] for i in a) for a in itertools.product(*groups.values())]
        assert len(set(values))==len(values)
        assert max(values)==sum(nums[i] for i in B)
        enumerated=len(values)
    else:
        # Maximum Prim tree, starting at a fixed vertex; independent of label-order greedy.
        n=f['vertices'];adj=[[] for _ in range(n)]
        for i,(u,v) in enumerate(f['edges']):adj[u].append((v,i));adj[v].append((u,i))
        visited={0};heap=[(-mu[i],i,v) for v,i in adj[0]];heapq.heapify(heap);B=[]
        while heap and len(visited)<n:
            neg,i,v=heapq.heappop(heap)
            if v in visited:continue
            visited.add(v);B.append(i)
            for w,j in adj[v]:
                if w not in visited:heapq.heappush(heap,(-mu[j],j,w))
        assert len(visited)==n and len(B)==r;B.sort()
        K={}
        tree=[[] for _ in range(n)]
        for i in B:
            u,v=f['edges'][i];tree[u].append((v,i));tree[v].append((u,i))
        for i,(source,target) in enumerate(f['edges']):
            if i in B:continue
            parent={source:(-1,-1)};queue=[source]
            for u in queue:
                for v,j in tree[u]:
                    if v not in parent:parent[v]=(u,j);queue.append(v)
            path=[];v=target
            while v!=source:v,j=parent[v];path.append(j)
            K[i]=sorted(path)
        enumerated=0
        if d==16:
            exact=[];nums=f['mean_numerators_base2_52']
            for a in itertools.combinations(range(d),r):
                if independent(f,a):exact.append(sum(nums[i] for i in a))
            assert len(exact)==len(set(exact));assert max(exact)==sum(nums[i] for i in B);enumerated=len(exact)
    assert B==f['planted_basis'];outside=[];C=0.
    for i,exchange in K.items():
        direct=[j for j in B if independent(f,[x for x in B if x!=j]+[i])]
        assert sorted(exchange)==sorted(direct)
        m=min(mu[j] for j in exchange);gap=m-mu[i];assert gap>0
        p=mu[i];I=math.fsum([p*math.log(p/m),(1-p)*math.log((1-p)/(1-m))])
        C+=gap/I;outside.append(dict(i=i,K=sorted(exchange),gap=gap,m=m,I=I))
    return dict(B_star=B,C_star=C,optimal_reward=math.fsum(mu[B]),outside=outside,enumerated_basis_count=enumerated,
        all_subset_values_distinct_exact=True,method='group maxima / maximum Prim tree, path/cycle exchange checks, integer mean certificate')

def audit(config,df):
    out=dict(checked_utc=now(),configuration_sha256=sha256(CONFIG),n_runs=0,n_checkpoints=0,n_actions=0,
             n_logged_oracle_requests=0,n_build_costs=0,benchmarks={},per_run=[])
    for f in config['fixtures']:
        b=independent_benchmark(f);arch=config['benchmarks'][f['name']]
        assert abs(b['C_star']-arch['C_star'])<1e-8 and b['B_star']==arch['B_star']
        for x in b['outside']:
            ref=next(a for a in arch['outside'] if a['i']==x['i']);assert x['K']==ref['K']
        out['benchmarks'][f['name']]=b
        d,r=f['d'],f['r'];opt=arch['optimal_reward'];mu=np.array(f['mu'])
        # Evaluator cache only, never visible to a learner or used to reduce its query count.
        validity={};members={};loss={}
        def valid(mask):
            if mask not in validity:validity[mask]=independent(f,[i for i in range(d) if mask>>i&1])
            return validity[mask]
        def action(mask):
            if mask not in members:
                a=[i for i in range(d) if mask>>i&1];assert len(a)==r and valid(mask)
                members[mask]=a;loss[mask]=opt-sum(f['mu'][i] for i in a)
            return members[mask],loss[mask]
        for (seed,policy),g in df[df.fixture==f['name']].groupby(['seed','policy']):
            g=g.sort_values('t');assert g.t.tolist()==config['checkpoints']
            assert (g.regret.diff().dropna()>=-1e-7).all() and (g.queries.diff().dropna()>=0).all()
            prev_N=np.zeros(d);prev_S=np.zeros(d)
            for _,x in g.iterrows():
                N=np.array(json.loads(x.N),np.int64);S=np.array(json.loads(x.S),np.int64)
                assert N.sum()==r*x.t and np.all(S<=N) and np.all(S>=prev_S) and np.all(N>=prev_N)
                assert np.all(S>=0);prev_N=N;prev_S=S;N2=np.zeros(d,np.int64);terms=[];nr=0
                for mask,n in json.loads(x.action_counts):
                    a,gap=action(mask);N2[a]+=n;terms.append(n*gap);nr+=n
                assert nr==x.t and np.array_equal(N2,N)
                assert abs(math.fsum(terms)-x.regret)<1e-7*max(1.,x.regret)
                assert abs(x.t*opt-float(np.dot(N,mu))-x.regret)<1e-6*max(1.,x.regret)
                phases=json.loads(x.stage_rounds);regrets=json.loads(x.stage_regret)
                assert sum(phases)==x.t and abs(sum(regrets)-x.regret)<1e-7*max(1.,x.regret)
                if policy=='klosm':assert r*x.t<=x.queries<=d*x.t
                out['n_checkpoints']+=1
            final=g.iloc[-1];key=f'{f["name"]}_s{seed:04d}_{policy}'
            qcount=0;inside=False;lastq=0;first_trigger=None;lastqtime=-1;builds=0
            events_path=DIRECTORY/'raw'/(key+'.events.jsonl')
            with events_path.open() as file:
                for line in file:
                    event=json.loads(line);kind=event['event']
                    if kind=='oracle':
                        assert valid(event['mask'])==bool(event['answer']);qcount+=1;lastqtime=event['t']
                        if policy=='boot_target':assert not inside,'Query inside repair'
                        continue
                    if policy=='boot_target':
                        if kind in ['initial','prefix_build','certificate_build']:
                            cost=event['queries']-lastq;assert 0<=cost<=arch['c_dr'];lastq=event['queries'];builds+=1
                        if kind=='prefix_complete':assert event['queries']<=8*arch['c_dr'];lastq=event['queries']
                        if kind=='repair_start':inside=True;repair_q=event['queries'];first_trigger=event['t'] if first_trigger is None else first_trigger
                        if kind in ['repair_complete','fallback_start']:
                            assert event['queries']==repair_q
                            if kind=='repair_complete':inside=False
            if policy!='klosm':
                assert qcount==final.queries and lastqtime==final.last_query,(key,qcount,final.queries,lastqtime,final.last_query)
            if policy=='boot_target':
                assert builds==final.builds and final.prefix_builds==8
                assert final.prefix_queries<=8*arch['c_dr']
                assert inside==(final.phase in ACTIVE)
            out['per_run'].append(dict(fixture=f['name'],seed=int(seed),policy=policy,checkpoints=len(g),
                queries=int(final.queries),logged_requests=qcount,builds_audited=builds,first_trigger_round=first_trigger,
                active_repair=final.phase in ACTIVE,last_observed_query=int(final.last_query)))
            out['n_runs']+=1;out['n_actions']+=int(final.t);out['n_logged_oracle_requests']+=qcount;out['n_build_costs']+=builds
        print('AUDITED',f['name'],flush=True)
    assert out['n_runs']==384 and out['n_checkpoints']==384*12
    out.update(all_feasible=True,all_observation_and_regret_identities=True,all_logged_queries_counted=True,no_queries_in_repair=True,
        mathematical_cores_unchanged=all(sha256(ROOT/p)==h for p,h in config['source_at_freeze'].items() if p.endswith('.cpp')),
        caveat='KL-OSM query stream is not individually logged; its count is checked by bounds and independent decision replays. Every environment play was checked at runtime.')
    (DIRECTORY/'validation.json').write_text(json.dumps(out,indent=2)+'\n');return out

def summarize(config,df):
    df=df.copy();df['rho_R']=df.regret/(df.C_star*np.log(np.maximum(df.t,2)))
    df['active_repair']=df.phase.isin(ACTIVE).astype(int);df['ever_repair']=(df.repairs_started>0).astype(int)
    df['correct_learning']=((df.certificate_correct==1)&df.phase.isin(['cover','learning'])).astype(int)
    df['optimal_basis']=(df.basis_optimal==1).astype(int)
    metrics=['regret','rho_R','queries','active_repair','ever_repair','correct_learning','optimal_basis'];rows=[]
    fmap={f['name']:f for f in config['fixtures']}
    for (f,p,t),g in df.groupby(['fixture','policy','t']):
        row=dict(fixture=f,policy=p,t=t,d=fmap[f]['d'],family='partition' if fmap[f]['type']==1 else 'graphic',nominal_gap=fmap[f]['nominal_gap'],n=len(g))
        for k in metrics:
            for suffix,v in stats(g[k]).items():row[k+'_'+suffix]=v
        for k in ['active_repair','ever_repair','correct_learning','optimal_basis']:
            count=int(g[k].sum());row[k+'_count']=count;row[k+'_wilson_low'],row[k+'_wilson_high']=wilson(count,len(g))
        rows.append(row)
    pd.DataFrame(rows).to_csv(DIRECTORY/'summary_by_fixture.csv',index=False)
    seed=df.groupby(['policy','t','seed'])[metrics].mean().reset_index();seed.to_csv(DIRECTORY/'seed_averages.csv',index=False)
    rows=[]
    for (p,t),g in seed.groupby(['policy','t']):
        row=dict(policy=p,t=t,seed_replicates=len(g),instance_count=len(config['fixtures']))
        for k in metrics:
            for suffix,v in stats(g[k]).items():row[k+'_'+suffix]=v
        raw=df[(df.policy==p)&(df.t==t)];row['run_count']=len(raw)
        for k in ['active_repair','ever_repair','correct_learning','optimal_basis']:row[k+'_count']=int(raw[k].sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(DIRECTORY/'summary_aggregate.csv',index=False)
    final=df[df.t==config['horizon']];pairs=[];quant=[]
    for fixture,g in [('aggregate',final)]+list(final.groupby('fixture')):
        byseed=g.groupby(['policy','seed'])[['regret','queries','rho_R']].mean()
        for reference in ['klosm','maub']:
            a=byseed.loc['boot_target'];b=byseed.loc[reference];assert a.index.equals(b.index)
            row=dict(fixture=fixture,candidate='boot_target',reference=reference)
            for metric in ['regret','queries','rho_R']:
                for suf,v in stats(a[metric]-b[metric]).items():row[metric+'_difference_'+suf]=v
                row[metric+'_ratio_of_means']=float(a[metric].mean()/b[metric].mean())
            pairs.append(row)
        for p,z in g.groupby('policy'):
            row=dict(fixture=fixture,policy=p,n=len(z))
            for k in ['regret','queries','rho_R']:
                for q,v in zip(config['analysis']['quantiles'],np.quantile(z[k],config['analysis']['quantiles'])):row[f'{k}_q{round(100*q)}']=float(v)
            quant.append(row)
    pd.DataFrame(pairs).to_csv(DIRECTORY/'paired_differences.csv',index=False);pd.DataFrame(quant).to_csv(DIRECTORY/'final_quantiles.csv',index=False)
    phase=[]
    for _,x in final.iterrows():
        counts=json.loads(x.stage_rounds);regrets=json.loads(x.stage_regret)
        for name,indices in {'prefix':[0],'learning':[1,2],'repair':[3,4,5],'baseline':[6,7]}.items():
            phase.append(dict(fixture=x.fixture,seed=x.seed,policy=x.policy,component=name,rounds=sum(counts[i] for i in indices),regret=sum(regrets[i] for i in indices)))
    pd.DataFrame(phase).to_csv(DIRECTORY/'phase_runs.csv',index=False)
    pd.DataFrame(phase).groupby(['policy','component'])[['rounds','regret']].mean().reset_index().to_csv(DIRECTORY/'phase_summary.csv',index=False)
    fixtures=[]
    for f in config['fixtures']:
        b=config['benchmarks'][f['name']];fixtures.append(dict(fixture=f['name'],d=f['d'],r=f['r'],family='partition' if f['type']==1 else 'graphic',nominal_gap=f['nominal_gap'],actual_gap=f['actual_minimum_exchange_gap'],C_star=b['C_star'],c_dr=b['c_dr'],n_seeds=len(config['seeds'])))
    pd.DataFrame(fixtures).to_csv(DIRECTORY/'fixture_summary.csv',index=False)
    return df

def main():
    a=argparse.ArgumentParser();a.add_argument('--summaries-only',action='store_true');args=a.parse_args()
    config=json.loads(CONFIG.read_text());df=collect(config,DIRECTORY)
    if not args.summaries_only:audit(config,df)
    summarize(config,df)
    print(pd.read_csv(DIRECTORY/'summary_aggregate.csv').query('t==1000000')[['policy','regret_mean','regret_hw95','queries_mean','queries_hw95','active_repair_count','correct_learning_count']].to_string(index=False))
if __name__=='__main__':main()
