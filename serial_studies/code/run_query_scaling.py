"""Run the balanced-rank secondary study from the frozen configuration."""
import argparse
from experiment_common import ROOT,execute
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/query_scaling.json');p.add_argument('--output',default='query_scaling');p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true');p.add_argument('--max-jobs',type=int);a=p.parse_args()
    execute(ROOT/a.config,a.output,a.workers,resume=a.resume,max_jobs=a.max_jobs)
