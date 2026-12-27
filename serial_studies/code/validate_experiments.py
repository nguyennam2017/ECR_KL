"""Structural checks, independent replay, and numerical crosscheck."""
from __future__ import annotations
import argparse
import itertools
import json
import math
from pathlib import Path
import subprocess
import numpy as np
from experiment_common import ROOT,PRIMARY_ID,primary_fixtures,independent,benchmark,write_spec,write_json,sha256,now
from reference_learner import replay,_build

def truth_table(f):
    return np.array([independent(f,[i for i in range(f['d']) if m>>i&1]) for m in range(1<<f['d'])],dtype=np.bool_)

def structural_checks():
    result=[]
    for f in primary_fixtures():
        truth=truth_table(f);d,r=f['d'],f['r'];tested=0;maxq=0
        for order in itertools.permutations(range(d)):
            B,base,out,partners,cover,q=_build(np.array(order),r,truth)
            assert q<=d+(d-r)*math.ceil(math.log2(r));maxq=max(maxq,int(q))
            positions=np.argsort(np.array(order))
            for i in out:
                valid=[int(j) for j in B if truth[(int(base) ^ (1<<int(j))) | (1<<int(i))]]
                assert partners[i]==max(valid,key=lambda j:positions[j])
            assert all(truth[m] and int(m).bit_count()==r for m in cover)
            tested+=1
        bases=[b for b in itertools.combinations(range(d),r) if independent(f,b)]
        opt=max(bases,key=lambda b:sum(f['mu'][i] for i in b));c=0.
        for i in range(d):
            if i in opt:continue
            replacements=[j for j in opt if tuple(sorted((set(opt)-{j})|{i})) in bases]
            m=min(f['mu'][j] for j in replacements);p=f['mu'][i]
            from scipy.special import xlogy
            kl=float(xlogy(p,p/m)+xlogy(1-p,(1-p)/(1-m)))
            c+=(m-p)/kl
        assert abs(c-benchmark(f)['C_star'])<1e-10
        result.append(dict(fixture=f['name'],priorities=tested,max_build_queries=maxq,C_star=c,passed=True))
    write_json(ROOT/'checks/structural_checks.json',dict(timestamp=now(),results=result,total_priorities=sum(x['priorities'] for x in result)))
    return result

def replay_checks():
    directory=ROOT/'checks/reference';directory.mkdir(parents=True,exist_ok=True);cases=[]
    fixtures=primary_fixtures()+[dict(name='rank_one',id=8,d=3,r=1,type=0,mu=[.25,.75,.50])]
    for f in fixtures:
        for policy in ['full','greedy']:
            T=200000 if f['d']==8 else 100000;seed=2000+f['id']
            path=directory/f"{f['name']}_{policy}.txt";write_spec(path,f,PRIMARY_ID,seed,[T]);runs=[]
            for mode in [0,48,60]:
                prefix=directory/f"{f['name']}_{policy}_{mode}";trace=str(prefix)+'.trace' if mode==0 else '-'
                subprocess.run([str(ROOT/'code/simulator'),str(path),str(prefix),policy,str(T),str(mode),trace],text=True,capture_output=True,check=True)
                runs.append(json.loads(Path(str(prefix)+'.jsonl').read_text().splitlines()[-1]))
            assert runs[0]==runs[1]==runs[2],f"Root-mode mismatch on {f['name']} {policy}"
            trace=np.fromfile(directory/f"{f['name']}_{policy}_0.trace",dtype='<u4').reshape(-1,2)
            mismatch,N,S,n,s,Q,K,C,last,events=replay(trace,truth_table(f),f['d'],f['r'],policy=='full',48)
            assert mismatch==0,f'Action mismatch at t={mismatch}'
            expected=runs[0]
            for name,x in [('N',N),('S',S)]:assert np.array_equal(x,expected[name])
            assert Q==expected['queries']
            if policy=='full':
                assert np.array_equal(n,expected['n']) and np.array_equal(s,expected['s'])
                assert K==expected['builds'] and C==expected['ordering_completed'] and last==expected['last_rebuild']
                expected_events=[x for x in map(json.loads,Path(str(directory/f"{f['name']}_{policy}_0")+'.events.jsonl').read_text().splitlines()) if x['event'] in ['ordering_start','ordering_complete','build']]
                assert len(expected_events)==len(events)
                for x,evt in zip(expected_events,events):
                    assert x['t']==evt[1] and x['queries']==evt[3]
                    if x['event']=='ordering_complete':assert x['cycles']==evt[2]
            losses={int(a):benchmark(f)['optimal_reward']-sum(f['mu'][i] for i in range(f['d']) if int(a)>>i&1) for a in np.unique(trace[:,0])}
            values,counts=np.unique(trace[:,0],return_counts=True)
            reconstructed=sum(losses[int(a)]*int(c) for a,c in zip(values,counts))
            assert abs(reconstructed-expected['regret'])<1e-6
            assert all(truth_table(f)[a] for a in values)
            cases.append(dict(fixture=f['name'],policy=policy,T=T,seed=seed,decisions_identical=True,root_modes=[0,48,60],completed=expected['ordering_completed'],trace_sha256=sha256(directory/f"{f['name']}_{policy}_0.trace"),events=events.tolist()))
            print('PASS',f['name'],policy,T,flush=True)
    write_json(ROOT/'checks/reference_crosscheck.json',dict(timestamp=now(),cases=cases,total_decisions=sum(c['T'] for c in cases),reference_source_sha256=sha256(ROOT/'code/reference_learner.py'),engine_source_sha256=sha256(ROOT/'code/simulator.cpp')))
    return cases

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['all','structural','reference'],default='all');a=p.parse_args()
    if a.mode in ('all','structural'):print(structural_checks(),flush=True)
    if a.mode in ('all','reference'):replay_checks()
