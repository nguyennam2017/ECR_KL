"""Exhaustive checks from the basis axioms, with integer-valued weak orders.

This checks deterministic identities, not the stochastic/infinite-horizon proof.
No list of matroids or ranks is imported from an external dataset.
"""
from __future__ import annotations
import itertools as it, json, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def weak_orders(d:int)->np.ndarray:
    return np.asarray([w for L in range(1,d+1) for w in it.product(range(L),repeat=d) if len(set(w))==L],dtype=np.int64)

def matroids(d:int,r:int):
    candidates=[sum(1<<i for i in S) for S in it.combinations(range(d),r)]
    E=(1<<d)-1
    for flags in range(1,1<<len(candidates)):
        B=[b for k,b in enumerate(candidates) if flags>>k&1]
        union=0
        for b in B:union|=b
        if union!=E:continue
        bs=set(B);valid=True
        for a in B:
            if not valid:break
            for b in B:
                for x in range(d):
                    if (a>>x&1) and not(b>>x&1):
                        if not any(((a^(1<<x))|(1<<y)) in bs for y in range(d) if (b>>y&1) and not(a>>y&1)):
                            valid=False;break
                if not valid:break
        if valid:yield B

def main():
    begin=time.monotonic();stats=[]
    for d in range(2,6):
        W=weak_orders(d)
        for r in range(1,d):
            rec=dict(d=d,r=r,matroids=0,weak_orders=len(W),instances=0,nonunique_instances=0,insertion_identities=0,exchange_charge_inequalities=0,zero_coefficient_with_suboptimal_actions=0)
            for B in matroids(d,r):
                rec['matroids']+=1;rec['instances']+=len(W)
                M=np.asarray([[int(b>>i&1) for i in range(d)] for b in B],dtype=np.int64)
                scores=W@M.T;best=scores.max(axis=1);opt=scores==best[:,None]
                gap=np.stack([best-scores[:,M[:,i].astype(bool)].max(axis=1) for i in range(d)],axis=1)
                assert np.all(gap>=0)
                union_opt=(opt.astype(np.int64)@M)>0
                assert np.array_equal(gap==0,union_opt)
                assert np.all(best[:,None]-scores>=gap@M.T)
                rec['exchange_charge_inequalities']+=scores.size
                rec['nonunique_instances']+=int(np.sum(opt.sum(axis=1)>1))
                rec['zero_coefficient_with_suboptimal_actions']+=int(np.sum((gap.sum(axis=1)==0)&np.any(~opt,axis=1)))
                bs=set(B)
                for j,b in enumerate(B):
                    rows=np.flatnonzero(opt[:,j])
                    for i in range(d):
                        if b>>i&1:continue
                        K=[k for k in range(d) if b>>k&1 and ((b^(1<<k))|(1<<i)) in bs]
                        assert K
                        threshold=W[rows][:,K].min(axis=1)
                        assert np.array_equal(gap[rows,i],threshold-W[rows,i])
                        rec['insertion_identities']+=len(rows)
            stats.append(rec)
    totals={k:sum(s[k] for s in stats) for k in ['matroids','instances','nonunique_instances','insertion_identities','exchange_charge_inequalities','zero_coefficient_with_suboptimal_actions']}
    out={'status':'passed','scope':'Every labeled loopless matroid with 2 <= d <= 5 and 1 <= r < d, every labeled weak order, and every optimal reference basis. Exact integer arithmetic for all asserted equalities.','by_dimension_rank':stats,'totals':totals,'elapsed_seconds':time.monotonic()-begin}
    (ROOT/'results/structural_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
