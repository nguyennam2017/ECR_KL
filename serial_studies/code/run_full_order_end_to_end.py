"""Run the preregistered pilot or confirmatory Full-Order comparison."""
import argparse
from experiment_common import ROOT,execute
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/full_order_end_to_end.json');p.add_argument('--output',default='full_order_end_to_end');p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true');p.add_argument('--max-jobs',type=int);a=p.parse_args()
    execute(ROOT/a.config,a.output,a.workers,resume=a.resume,max_jobs=a.max_jobs)
