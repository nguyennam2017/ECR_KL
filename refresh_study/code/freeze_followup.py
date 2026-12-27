"""Write the one-shot follow-up protocol before any follow-up reward run.

This design follows inspection of the archived results. It is not an external
preregistration. No parameter search is included: all four policies are retained.
"""
from pathlib import Path
import datetime, hashlib, json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SUPP=ROOT.parent
sys.path.insert(0,str(SUPP/'parallel/code'))
from experiment_common import independent, benchmark

def freeze():
    output=ROOT/'results/protocol.json'
    if output.exists(): raise SystemExit('Protocol already exists; do not overwrite a frozen study.')
    rng=np.random.default_rng(202609197313)
    fixtures=[]
    for family,typ in [('graphic',2),('binary_linear',3)]:
        for d in (16,32):
            r=d//2
            for topology in range(2):
                if typ==2:
                    # A cycle plus random chords has one matroid component.
                    nv=r+1
                    edges=[(i,(i+1)%nv) for i in range(nv)]
                    used={tuple(sorted(e)) for e in edges}
                    chords=[(i,j) for i in range(nv) for j in range(i+1,nv) if (i,j) not in used]
                    ix=rng.choice(len(chords),size=d-nv,replace=False)
                    edges += [chords[int(i)] for i in ix]
                    f=dict(type=typ,d=d,r=r,vertices=nv,groups=[0]*d,edges=edges)
                else:
                    # The all-ones column joins all basis vectors in one
                    # fundamental circuit; all other columns are nonzero.
                    columns=[1<<i for i in range(r)]+[(1<<r)-1]+[int(rng.integers(1,1<<r)) for _ in range(r-1)]
                    f=dict(type=typ,d=d,r=r,vertices=0,groups=[0]*d,edges=[(x,0) for x in columns])
                B=[]
                for i in range(d):
                    if independent(f,B+[i]): B.append(i)
                    if len(B)==r: break
                assert len(B)==r
                outside=[i for i in range(d) if i not in B]
                anchor=dict(zip(B,map(float,rng.uniform(.57,.83,size=r))))
                multipliers=rng.uniform(1,2,size=d-r);multipliers[0]=1
                permutation=list(map(int,rng.permutation(d)))
                for gap in (.01,.05):
                    mu=anchor.copy()
                    for k,i in enumerate(outside):
                        partners=[j for j in B if independent(f,[x for x in B if x!=j]+[i])]
                        mu[i]=min(anchor[j] for j in partners)-gap*float(multipliers[k])
                    out=dict(f,id=len(fixtures),name=f'{family}_d{d}_top{topology}_g{int(100*gap):02d}',family=family,topology=topology,nominal_gap=gap)
                    out['mu']=[mu[i] for i in permutation]
                    out['groups']=[f['groups'][i] for i in permutation]
                    out['edges']=[f['edges'][i] for i in permutation]
                    out['benchmark']=benchmark(out)
                    fixtures.append(out)
    cfg=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        design_note=__doc__,generator_seed=202609197313,experiment_id=202609197314,
        horizon=1000000,seeds=list(range(731301,731309)),fixtures=fixtures,
        checkpoints=[2048,8192,32768,131072,200000,500000,1000000],
        policies=['parallel','refresh','greedy','flag'],refresh_times=[8192,32768,131072],
        h0=2048,K=8,c=6,credits='d',recognition='capacity-one in ECR/flag; cap-eight common accounting reported separately',
        primary_endpoint='paired refresh-minus-parallel regret at T=1e6, pooled over all 16 fixed fixtures',
        secondary_endpoints=['raw and 16-entry-cached queries','regret relative to both exact greedy baselines','per-family results','all checkpoints','active repairs','correct mean certificates','correct insertion partners conditional on optimal basis','global and late-window sampling rates','joint regret + lambda * queries'],
        uncertainty='Student t interval across eight seed-level averages over the fixed fixture set. Descriptive family/dimension/gap results are not independent hypothesis tests.',
        no_selection='No outcome-based exclusions, extensions, parameter changes, or best-seed selection. All four policies and all horizons in the fixed protocol are retained.',
        source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'code/refresh_engine.cpp']})
    output.write_text(json.dumps(cfg,indent=2)+'\n')
    (ROOT/'results/protocol.sha256').write_text(hashlib.sha256(output.read_bytes()).hexdigest()+'  protocol.json\n')
    print(f'Frozen {len(fixtures)} fixtures, {len(fixtures)*len(cfg["seeds"])*len(cfg["policies"])} trajectories.')
if __name__=='__main__': freeze()
