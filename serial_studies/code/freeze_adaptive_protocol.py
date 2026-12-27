"""Freeze development, held-out, and decision-gap protocols before policy runs."""
from pathlib import Path
import json, numpy as np, itertools, copy
from experiment_common import ROOT, benchmark, independent, now, sha256, primary_fixtures

def generated(split):
    out=[]
    for fam,base in enumerate(primary_fixtures()):
        for difficulty in range(2):
            f=copy.deepcopy(base);f['id']=10*split+2*fam+difficulty
            f['name']=f'{base["name"]}_{"dev" if split==1 else "hold"}_{"wide" if difficulty==0 else "narrow"}'
            rng=np.random.default_rng(np.random.SeedSequence([20260916148,split,fam,difficulty]))
            centers=np.linspace(.15,.85,8) if difficulty==0 else np.linspace(.30,.70,8)
            means=centers+rng.uniform(-.015,.015,8)
            f['mu']=means[rng.permutation(8)].tolist()
            # Structural fixtures are fixed; assignments to labels are new.
            values=sorted(sum(f['mu'][i] for i in B) for B in itertools.combinations(range(8),4) if independent(f,B))
            f['minimum_basis_value_separation']=min(np.diff(values))
            assert f['minimum_basis_value_separation']>1e-12
            f['difficulty']='wide' if difficulty==0 else 'narrow'
            out.append(f)
    return out

def pol(name,base=None,h0=0,K=0):return dict(name=name,base=base or name,h0=h0,K=K)

def save(name,x):
    path=ROOT/'configs'/name
    if path.exists():raise RuntimeError('Will not overwrite frozen protocol '+str(path))
    path.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')

def main():
    protocol=dict(frozen_utc=now(),source_at_freeze={p.name:sha256(p) for p in (ROOT/'code').glob('simulator*.cpp')},
        source_version='V147 frozen algorithms + finite-prefix/targeted appendix variants',
        alpha_eta='1/(8d), unchanged',root_mode=0,
        seed_convention='SeedSequence([experiment_id, fixture_id, seed_id, coordinate_id]) -> uint64 -> splitmix64',
        hypothesis='Initialization reduces the repair transient; targeted refinement need not dominate end to end.',
        selection='Within each prefix family, minimize the arithmetic mean across six development fixtures of seed-mean R/(C_star log T), using targeted refinement. Ties within 1e-9 break by mean queries, then h0, then K. Apply selected prefix unchanged to both refinement variants. No held-out re-selection.',
        tests='Two-sided unadjusted 95% Student intervals; paired differences; mean over seeds per fixture; no claims of asymptotic convergence. All active repairs are censored, never excluded.',
        exclusions='None based on performance. Computational failures reported and same seed retried only after documented implementation correction.')
    dev=copy.deepcopy(protocol);dev.update(experiment_id=20260916481,fixtures=generated(1),seeds=list(range(8)),horizon=200000,
        checkpoints=[1,128,512,2048,5000,20000,100000,200000],study='development',policies=[])
    for h in [128,512,2048]:
        dev['policies'].append(pol(f'warm_target_h{h}','warm_target',h))
        for k in [2,4,8]:dev['policies'].append(pol(f'boot_target_h{h}_k{k}','boot_target',h,k))
    dev['benchmarks']={f['name']:benchmark(f) for f in dev['fixtures']}
    save('adaptive_development.json',dev)
    confirm=copy.deepcopy(protocol);confirm.update(experiment_id=20260916482,fixtures=generated(2),seeds=list(range(32)),horizon=1000000,
        checkpoints=[1,128,512,2048,5000,10000,20000,50000,100000,200000,500000,1000000],study='held_out',
        policies=[pol('ecr'),pol('target'),pol('warm','warm',-1),pol('warm_target','warm_target',-1),pol('boot','boot',-1,-1),pol('boot_target','boot_target',-1,-1),pol('klosm'),pol('maub'),pol('greedy')])
    confirm['benchmarks']={f['name']:benchmark(f) for f in confirm['fixtures']}
    save('adaptive_held_out_template.json',confirm)
    legacy=copy.deepcopy(confirm);legacy.update(experiment_id=2026091601,fixtures=primary_fixtures(),study='legacy_new_replays',seeds=list(range(32)))
    legacy['benchmarks']={f['name']:benchmark(f) for f in legacy['fixtures']}
    legacy['interpretation']='Exploratory established fixtures, same V147 shared-stream seeds. Not held-out evidence.'
    save('adaptive_legacy_template.json',legacy)
    gap=copy.deepcopy(confirm);gap.update(experiment_id=20260916483,study='ordering_gap',seeds=list(range(16)),fixtures=[],policies=[pol('full'),pol('warm_target','warm_target',-1),pol('boot_target','boot_target',-1,-1)])
    perm=[4,0,5,1,6,2,7,3] # fixed labels put a suboptimal coordinate first
    for j,delta in enumerate([.08,.04,.02,.01]):
        mu=[.90,.80,.70,.60,.45,.30+delta/2,.30-delta/2,.15]
        gap['fixtures'].append(dict(name=f'gap_{delta:.2f}',id=j,d=8,r=4,type=0,mu=[mu[i] for i in perm],delta=delta,decision_gap=.15))
    gap['benchmarks']={f['name']:benchmark(f) for f in gap['fixtures']}
    gap['interpretation']='Both changing means remain outside B_star; decision boundary gap stays .15. Fixed cap 1e6, no outcome-dependent extension; report right-censoring.'
    save('adaptive_gap_template.json',gap)
    print('FROZEN',now())
if __name__=='__main__':main()
