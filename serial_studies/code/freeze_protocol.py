"""Create configurations once; fail rather than silently replace a frozen protocol."""
from experiment_common import *
if __name__=='__main__':
    for name,config in [
        ('full_order_pilot',dict(experiment_id=PRIMARY_ID,fixtures=primary_fixtures(),seeds=list(range(1000,1008)),policies=['full'],horizon=1000000,checkpoints=CHECKPOINTS)),
        ('full_order_end_to_end',dict(experiment_id=PRIMARY_ID,fixtures=primary_fixtures(),seeds=list(range(32)),policies=['full','greedy'],horizon=1000000,checkpoints=CHECKPOINTS)),
        ('query_scaling',dict(experiment_id=SCALING_ID,fixtures=scaling_fixtures(),seeds=list(range(16)),policies=['full'],horizon=2000000,checkpoints=CHECKPOINTS+[2000000]))]:
        path=ROOT/'configs'/(name+'.json')
        if path.exists():raise RuntimeError(f'{path} already exists')
        config.update(frozen_utc=now(),root_mode=0,save_trace=False,
            extension_rule='extend SAME seeds only when <90% have >=1 completed ordering and a correct certificate in learning at base horizon',
            extension_horizon=5000000 if name=='query_scaling' else 2000000,
            seed_convention='SeedSequence([experiment_id, fixture_id, seed_id, coordinate_id]) -> uint64 -> splitmix64 coordinate stream',
            benchmarks={f['name']:benchmark(f) for f in config['fixtures']})
        write_json(path,config);print(path.name,sha256(path))
