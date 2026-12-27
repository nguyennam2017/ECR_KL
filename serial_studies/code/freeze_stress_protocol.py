"""Freeze V149 robustness fixtures and analysis before executing any policy.
No simulator outcomes enter this construction. V148 engines remain unchanged.
"""
from __future__ import annotations
import heapq, itertools, json, math
from pathlib import Path
import numpy as np
from experiment_common import ROOT, benchmark, now, sha256

def tree_from_prufer(seq,n):
    degree=[1]*n
    for v in seq:degree[int(v)]+=1
    leaves=[i for i,x in enumerate(degree) if x==1];heapq.heapify(leaves);edges=[]
    for vv in seq:
        v=int(vv);leaf=heapq.heappop(leaves);edges.append(sorted([leaf,v]));degree[leaf]-=1;degree[v]-=1
        if degree[v]==1:heapq.heappush(leaves,v)
    edges.append(sorted([heapq.heappop(leaves),heapq.heappop(leaves)]));return edges

def tree_path(edges,n,source,target):
    adj=[[] for _ in range(n)]
    for j,(u,v) in enumerate(edges):adj[u].append((v,j));adj[v].append((u,j))
    stack=[(source,-1,[])]
    while stack:
        u,par,path=stack.pop()
        if u==target:return path
        for v,j in adj[u]:
            if v!=par:stack.append((v,u,path+[j]))
    raise ValueError('No tree path')

def fixture(family,d,delta,fid):
    r=d//2;rng=np.random.default_rng(np.random.SeedSequence([20260916490,family,d]))
    f=dict(name=f'{"partition" if family==1 else "graphic"}_d{d}_g{int(round(delta*100)):02d}',id=fid,d=d,r=r,type=family,nominal_gap=delta)
    anchors=rng.uniform(.55,.85,r)
    if family==1:
        sizes=[1,3,2,2]*(r//4);groups=[];old_basis=[];oldmu=[];outside=[]
        for j,size in enumerate(sizes):
            old_basis.append(len(groups));groups.append(j);oldmu.append(float(anchors[j]))
            for _ in range(size-1):groups.append(j);oldmu.append(0.);outside.append((len(groups)-1,[old_basis[-1]]))
        f['group_sizes']=sizes
    else:
        n=r+1;tree=tree_from_prufer(rng.integers(0,n,n-2),n)
        nonedges=sorted(set(itertools.combinations(range(n),2))-set(map(tuple,tree)))
        extras=[list(nonedges[int(i)]) for i in rng.choice(len(nonedges),d-r,replace=False)]
        edges=tree+extras;old_basis=list(range(r));oldmu=anchors.tolist()+[0.]*(d-r)
        outside=[(r+j,tree_path(tree,n,*edge)) for j,edge in enumerate(extras)];f['vertices']=n
    multipliers=rng.uniform(1.,3.,len(outside));multipliers[0]=1.
    for j,(i,path) in enumerate(outside):oldmu[i]=min(oldmu[k] for k in path)-delta*float(multipliers[j])
    permutation=rng.permutation(d).tolist();inverse={old:new for new,old in enumerate(permutation)}
    # Exact dyadic encoding: all subset values differ modulo 2^34.
    coarse=[int(math.floor(oldmu[i]*2**18)) for i in permutation]
    numerators=[(coarse[i]<<34)+(1<<i) for i in range(d)]
    f['mu']=[n/2**52 for n in numerators];f['mean_numerators_base2_52']=numerators
    f['label_permutation']=permutation;f['planted_basis']=sorted(inverse[i] for i in old_basis)
    f['gap_multipliers']=multipliers.tolist()
    if family==1:f['groups']=[groups[i] for i in permutation]
    else:f['edges']=[edges[i] for i in permutation]
    f['generation_note']='Tree/group anchors U[.55,.85]; outsider = least feasible planted removal minus delta*U[1,3], first multiplier 1. Labels permuted. Exact dyadic mean encoding.'
    b=benchmark(f);assert b['B_star']==f['planted_basis']
    actual=min(x['gap'] for x in b['outside']);assert abs(actual-delta)<5e-6
    f['actual_minimum_exchange_gap']=actual
    assert all(float(n/2**52)==m for n,m in zip(numerators,f['mu']))
    assert all(n%(1<<34)==(1<<i) for i,n in enumerate(numerators))
    f['all_subset_values_distinct_certificate']='mu_i=(q_i*2^34+2^i)/2^52; sum_i 2^i<2^32<2^34. Different subsets have different residues modulo 2^34.'
    return f

def main():
    path=ROOT/'configs/stress_robustness.json'
    if path.exists():raise RuntimeError('Refusing to overwrite frozen stress protocol')
    fixtures=[]
    for family in [1,2]:
        for d in [16,32]:
            for delta in [.02,.05]:fixtures.append(fixture(family,d,delta,len(fixtures)))
    sources={str(p.relative_to(ROOT)):sha256(p) for p in [ROOT/'code/simulator.cpp',ROOT/'code/simulator_v148.cpp',Path(__file__)]}
    config=dict(study='stress_robustness',experiment_id=20260916491,frozen_utc=now(),
        fixtures=fixtures,benchmarks={f['name']:benchmark(f) for f in fixtures},
        seeds=list(range(16)),horizon=1000000,checkpoints=[1,128,512,2048,5000,10000,20000,50000,100000,200000,500000,1000000],
        root_mode=0,policies=[dict(name='boot_target',base='boot_target',h0=2048,K=8),dict(name='klosm',base='klosm',h0=0,K=0),dict(name='maub',base='maub',h0=0,K=0)],
        source_at_freeze=sources,prefix_selection_sha256=sha256(ROOT/'configs/adaptive_prefix_selection.json'),
        seed_convention='SeedSequence([experiment_id,fixture_id,seed_id,coordinate_id]) -> uint64 -> splitmix64',
        analysis=dict(primary=['raw pseudo-regret','actual binary independence calls','fraction ever triggering repair','fraction in repair at T','run-level regret quantiles'],
            intervals='Unadjusted 95% Student intervals across 16 seeds per instance; aggregate uses 16 equal-weight instance averages. Wilson intervals per instance for repair proportions.',
            quantiles=[.1,.5,.9,.95,.99],paired_comparisons=['boot_target-klosm','boot_target-maub'],
            aggregation='Equal weights for eight fixed instances; intervals measure reward-stream uncertainty, not a population of matroids.',
            exclusions='None by outcome; active repairs retained in all means, intervals and quantiles.',
            stop_rule='Fixed T=1e6. No extension, no seed replacement, no hyperparameter re-selection, regardless of outcomes.'),
        interpretation='One fixed stress suite tests transfer of the V148-selected prefix. Not optimal tuning or a universal scaling law.',
        design_notes='Paired gap variants on each topology; capacity-one groups of sizes 1/2/3, graphic Prufer tree plus random non-tree edges. All dyadic subset sums distinct by exact certificate, not exhaustive float enumeration.')
    path.write_text(json.dumps(config,indent=2,sort_keys=True)+'\n')
    (ROOT/'checks/v149/protocol_freeze.json').write_text(json.dumps(dict(timestamp=now(),config_sha256=sha256(path),n_expected=384,source_sha256=sources),indent=2)+'\n')
    print('FROZEN',sha256(path))
    for f in fixtures:print(f['name'],'gap=',f['actual_minimum_exchange_gap'],'C*=',config['benchmarks'][f['name']]['C_star'])
if __name__=='__main__':main()
