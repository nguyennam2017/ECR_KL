"""Check fixed seed 0 at every stress fixture; no trajectory chosen by outcome."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
from experiment_common import ROOT,sha256,now
from run_stress_robustness import one
from reference_stress import replay_revision

def descriptor(f):
    desc=np.zeros((f['d']+1,4),np.int64);desc[0]=[f['type'],f['r'],f['d'],f.get('vertices',0)]
    for i in range(f['d']):
        desc[i+1,0]=f.get('groups',[0]*f['d'])[i]
        desc[i+1,1:3]=f.get('edges',[[0,0]]*f['d'])[i]
    return desc

def main():
    cfg=json.loads((ROOT/'configs/stress_robustness.json').read_text());results=[]
    # Fixed 30k-round prefixes, all eight fixtures and all three policies.
    T=30000
    for f in cfg['fixtures']:
        for p in cfg['policies']:
            states=[]
            for mode in [0,48,60]:
                c=dict(cfg,horizon=T,checkpoints=[1,128,512,2048,5000,10000,T],root_mode=mode)
                directory=ROOT/'checks/v149/reference'/f'root_{mode}'
                for sub in ['raw','specs']:(directory/sub).mkdir(parents=True,exist_ok=True)
                result=one(c,directory,f,0,p,True);prefix=directory/'raw'/result['key']
                final=json.loads(Path(str(prefix)+'.jsonl').read_text().splitlines()[-1])
                tracepath=Path(str(prefix)+'.trace');result.update(root_mode=mode,trace_sha256=sha256(tracepath))
                if mode==0:
                    trace=np.fromfile(tracepath,np.uint32).reshape(-1,2)
                    out=replay_revision(trace,descriptor(f),f['d'],f['r'],{'boot_target':5,'klosm':6,'maub':7}[p['name']],p['h0'],p['K'],48)
                    assert out[0]==0,(result['key'],'first mismatch',out[0])
                    for label,j in [('N',1),('S',2),('n',3),('s',4),('partner',13)]:assert np.array_equal(out[j],final[label]),(result['key'],label)
                    for label,j in [('queries',5),('builds',6),('repairs_started',7),('repairs_completed',8),('fallbacks',9),('candidate_accepted',10)]:assert out[j]==final[label],(result['key'],label,out[j],final[label])
                    # Compare unchanged first checkpoints against the confirmatory run.
                    oldpath=ROOT/'results/stress_robustness/raw'/(result['key']+'.jsonl')
                    if oldpath.exists():
                        confirm={x['t']:x for x in map(json.loads,oldpath.read_text().splitlines())}
                        for x in map(json.loads,Path(str(prefix)+'.jsonl').read_text().splitlines()):
                            if x['t'] in confirm:assert x==confirm[x['t']],(result['key'],'prefix replay')
                    result['reference_decisions']=T
                states.append(result);results.append(result)
            assert len({s['trace_sha256'] for s in states})==1,('Solver disagreement',f['name'],p['name'])
            print('VALIDATED',f['name'],p['name'],flush=True)
    report=dict(completed_utc=now(),n_trajectories=len(results),n_reference_decisions=sum(x.get('reference_decisions',0) for x in results),
        all_reference_states_match=True,all_three_solver_traces_identical=True,validation_selection='seed 0, all fixtures/policies, first 30000 rounds',
        limitation='Finite prefixes do not cover all long repairs; full-horizon accounting is audited separately.',results=results)
    (ROOT/'checks/v149/reference_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COMPLETE',report['n_reference_decisions'],flush=True)
if __name__=='__main__':main()
