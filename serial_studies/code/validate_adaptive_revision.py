"""Cross-check optimized decisions against independent replay and root solvers."""
from __future__ import annotations
import sys,json,itertools,copy,concurrent.futures as cf
from pathlib import Path
import numpy as np
from experiment_common import ROOT,primary_fixtures,independent,now,sha256
from run_adaptive_revision import one,compile_revision
from reference_adaptive import replay_revision
NAMES=['ecr','target','warm','warm_target','boot','boot_target','klosm','maub','greedy']

def validate_job(f,idx,T,mode):
    name=NAMES[idx];h=512 if idx in [2,3,4,5] else 0;k=4 if idx in [4,5] else 0
    c=dict(experiment_id=20260916480,checkpoints=[1,512,2048,T],horizon=T,root_mode=mode)
    d=ROOT/'checks/v148/reference'/f'root_{mode}'
    for sub in ['raw','specs']:(d/sub).mkdir(parents=True,exist_ok=True)
    p=dict(name=name,base=name,h0=h,K=k)
    result=one(c,d,f,idx,p,True)
    pre=d/'raw'/result['key'];tr=np.fromfile(str(pre)+'.trace',np.uint32).reshape(-1,2)
    final=json.loads(Path(str(pre)+'.jsonl').read_text().splitlines()[-1])
    if mode==0:
        truth=np.array([independent(f,[i for i in range(f['d']) if mask>>i&1]) for mask in range(1<<f['d'])],np.uint8)
        v=replay_revision(tr,truth,f['d'],f['r'],idx,h,k,48)
        assert v[0]==0,(result['key'],'mismatch round',v[0])
        for k1,j in [('N',1),('S',2),('n',3),('s',4)]:assert np.array_equal(v[j],final[k1]),(result['key'],k1)
        for k1,j in [('queries',5),('builds',6),('repairs_started',7),('repairs_completed',8),('fallbacks',9),('candidate_accepted',10)]:assert v[j]==final[k1],(result['key'],k1,v[j],final[k1])
        assert np.array_equal(v[13],final['partner']),result['key']
    # Independent regret/count audit from every saved action, not just final values.
    values=np.array([sum(f['mu'][i] for i in range(f['d']) if mask>>i&1) for mask in range(1<<f['d'])])
    best=max(values[m] for m in range(1<<f['d']) if m.bit_count()==f['r'] and independent(f,[i for i in range(f['d']) if m>>i&1]))
    regret=np.sum(best-values[tr[:,0]])
    assert abs(regret-final['regret'])<1e-6*max(1.,regret)
    result.update(final=final,trace_sha256=sha256(Path(str(pre)+'.trace')),root_mode=mode,reference_verified=mode==0)
    return result

def main():
    compile_revision();fixtures=primary_fixtures()+[dict(name='rank_one_validation',id=90,d=2,r=1,type=0,mu=[.05,.95])]
    jobs=[]
    for f in fixtures:
        for i in range(9):
            T=30000 if f['d']==2 else 100000
            for mode in [0,48,60]:jobs.append((f,i,T,mode))
    results=[]
    # First compile reference before concurrent calls.
    validate_job(fixtures[-1],0,30000,0)
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(lambda j:validate_job(*j),jobs):
            results.append(result)
            if len(results)%12==0:print('validated',len(results),'/',len(jobs),flush=True)
    grouped={}
    for x in results:grouped.setdefault(x['key'],[]).append(x)
    for k,v in grouped.items():
        assert len(v)==3
        assert len({x['trace_sha256'] for x in v})==1,('Numerical action disagreement',k)
    report=dict(completed_utc=now(),n_trajectories=len(results),n_reference_decisions=sum(x['horizon'] for x in results if x['root_mode']==0),
        all_decisions_identical=True,root_solver_modes=[0,48,60],all_three_solver_trajectories_identical=True,results=results,
        source_hashes={p.name:sha256(p) for p in [ROOT/'code/simulator_v148.cpp',ROOT/'code/reference_adaptive.py']})
    (ROOT/'checks/v148/reference_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ALL PASSED',report['n_reference_decisions'],flush=True)
if __name__=='__main__':main()
