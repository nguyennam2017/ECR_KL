"""Synthetic unit tests, never included as empirical policy outcomes."""
import json,subprocess,tempfile,sys,itertools,math
from pathlib import Path
import numpy as np
from experiment_common import ROOT,primary_fixtures,independent,sha256,now
from reference_adaptive import interval_partition


def main():
    src=(ROOT/'code/simulator_v148.cpp').read_text().split('int main(int argc,char**argv){try{')[0]
    src=src.replace('#include "simulator.cpp"','#include "'+str(ROOT/'code/simulator.cpp')+'"')
    test=r'''
#include <random>
int main(){
 std::mt19937 rng(148);std::uniform_real_distribution<double> u(0.,1.);
 for(int z=0;z<5000;++z){int d=2+z%9;
  RevisionLearner l(d,1,48,"klosm",0,0,[](Mask m){return pop(m)<=1;});
  std::shuffle(l.sigma.begin(),l.sigma.end(),rng);l.blocks.clear();
  for(int k=0;k<d;++k){if(k%3==0)l.blocks.push_back({});l.blocks.back().push_back(l.sigma[k]);}
  for(int i=0;i<d;++i){l.batch_x[i]=u(rng);l.widths[i]=.2*u(rng);}
  l.wa=z%d;l.wb=(z+1)%d;auto out=l.partition_from_intervals();
  std::cout<<std::setprecision(17)<<"{\"sigma\":";json_array(std::cout,l.sigma,d);
  std::cout<<",\"parents\":[";for(size_t j=0;j<l.blocks.size();++j){if(j)std::cout<<',';json_array(std::cout,l.blocks[j],l.blocks[j].size());}
  std::cout<<"],\"x\":";json_array(std::cout,l.batch_x,d);std::cout<<",\"w\":";json_array(std::cout,l.widths,d);
  std::cout<<",\"a\":"<<l.wa<<",\"b\":"<<l.wb<<",\"output\":[";
  for(size_t j=0;j<out.size();++j){if(j)std::cout<<',';json_array(std::cout,out[j],out[j].size());}std::cout<<"]}\n";
 }
 int calls=0;RevisionLearner l(2,1,48,"target",0,0,[&](Mask m){++calls;return pop(m)<=1;});
 l.stage=RevisionLearner::TARGET;l.wa=1;l.wb=0;l.cap=3;l.w=.05;l.widths.fill(.05);l.batch_N.fill(2);l.batch_S.fill(1);
 l.blocks={{0},{1}};l.finish_repair(0);assert(l.stage==RevisionLearner::FALLBACK&&l.fallbacks==1);
 int before=calls;for(int t=1;t<=6;++t){Mask a=l.decide_v(t);l.observe_v(a,0,t);if(t<6)assert(calls==before);}
 assert(l.stage==RevisionLearner::INITIAL_COVER&&l.repairs_completed==1&&l.fallbacks==1);
 assert(l.blocks.size()==1&&l.blocks[0].size()==2);std::cerr<<"FALSE_TIED_WITNESS_FALLBACK_PASSED\n";
}
'''
    with tempfile.TemporaryDirectory() as td:
        td=Path(td);(td/'test.cpp').write_text(src+test)
        subprocess.run(['g++','-O2','-std=c++17',str(td/'test.cpp'),'-o',str(td/'test')],check=True)
        proc=subprocess.run([str(td/'test')],check=True,capture_output=True,text=True)
    for line in proc.stdout.splitlines():
        row=json.loads(line);d=len(row['sigma']);parents=np.zeros(d,np.int64)
        for k,c in enumerate(row['parents']):
            for i in c:parents[i]=k
        order,block,sep=interval_partition(np.array(row['sigma']),parents,np.array(row['x']),np.array(row['w']),row['a'],row['b'])
        expected=[]
        for i in order:
            if not expected or block[expected[-1][0]]!=block[i]:expected.append([])
            expected[-1].append(int(i))
        assert expected==row['output'],row
    rng=np.random.default_rng(148);cases=0
    for f in primary_fixtures():
        d,r=f['d'],f['r'];bases=[list(B) for B in itertools.combinations(range(d),r) if independent(f,B)]
        best=max(sum(f['mu'][i] for i in B) for B in bases)
        for z in range(2000):
            B=bases[int(rng.integers(len(bases)))];outside=[i for i in range(d) if i not in B]
            partners={i:int(rng.choice([j for j in B if independent(f,[x for x in B if x!=j]+[i])])) for i in outside}
            a,b=rng.choice(d,2,replace=False);est=rng.random(d);g=float(rng.uniform(.01,.4));w=g/(4*d);log=math.log(32*d*d);cap=math.ceil(log/(2*w*w))
            low,high=sorted([est[a],est[b]]);width=np.maximum(w,np.maximum.reduce([np.zeros(d),low-est,est-high])/4)
            n=np.ceil(log/(2*width**2)).astype(np.int64);inc=np.zeros(d,np.int64)
            for i in outside:
                for j in B:
                    if j!=partners[i]:inc[j]+=n[i]
            mb=max(0,max(n[j]-inc[j] for j in B));counts=[mb]+[n[i] for i in outside]
            cover=[B]+[[j for j in B if j!=partners[i]]+[i] for i in outside]
            obtained=np.zeros(d,np.int64)
            for action,cnt in zip(cover,counts):
                for j in action:obtained[j]+=cnt
            assert np.all(obtained>=n) and max(counts)<=cap
            losses=[best-sum(f['mu'][i] for i in action) for action in cover]
            assert np.dot(counts,losses)<=cap*sum(losses)+1e-8
            assert sum(counts)<=len(cover)*cap
            cases+=1
    report=dict(completed_utc=now(),interval_partitions_checked=5000,phase_safeguards_checked=cases,
        false_tied_witness_fallback_terminates=True,source_sha256=sha256(ROOT/'code/simulator_v148.cpp'),
        interpretation='Synthetic state/schedule tests; not reward-run performance evidence.')
    (ROOT/'checks/v148/safeguards.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':main()
