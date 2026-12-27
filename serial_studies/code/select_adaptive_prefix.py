"""Development-only selection. Never reads held-out reward data."""
import json,copy,math
import numpy as np,pandas as pd
from experiment_common import ROOT,now,sha256


def main():
    config_path=ROOT/'configs/adaptive_development.json';c=json.loads(config_path.read_text())
    path=ROOT/'results/adaptive_development/runs.csv';df=pd.read_csv(path);df=df[df.t==c['horizon']].copy()
    assert len(df)==len(c['fixtures'])*len(c['seeds'])*len(c['policies'])
    df['rho_R']=df.regret/(df.C_star*np.log(df.t))
    byfixture=df.groupby(['base_policy','policy','h0','K','fixture'])[['rho_R','queries','regret']].mean().reset_index()
    table=byfixture.groupby(['base_policy','policy','h0','K'])[['rho_R','queries','regret']].mean().reset_index()
    table=table.sort_values(['base_policy','rho_R','queries','h0','K'])
    table.to_csv(ROOT/'results/adaptive_development/selection_grid.csv',index=False)
    byfixture.to_csv(ROOT/'results/adaptive_development/selection_by_fixture.csv',index=False)
    selected={}
    for family in ['warm_target','boot_target']:
        z=table[table.base_policy==family].copy();best=z.rho_R.min();z=z[z.rho_R<=best+1e-9].sort_values(['queries','h0','K'])
        selected[family]=z.iloc[0].to_dict()
    decision=dict(selected_utc=now(),development_data_sha256=sha256(path),configuration_sha256=sha256(config_path),
        criterion=c['selection'],selected=selected,held_out_data_accessed=False,
        selection_script_sha256=sha256(ROOT/'code/select_adaptive_prefix.py'))
    output=ROOT/'configs/adaptive_prefix_selection.json'
    if output.exists():raise RuntimeError('Refuse to reselect a locked prefix')
    output.write_text(json.dumps(decision,indent=2)+'\n')
    for study in ['held_out','legacy','gap']:
        template=ROOT/f'configs/adaptive_{study}_template.json';confirm=json.loads(template.read_text())
        for p in confirm['policies']:
            if p['h0']==-1:
                family='boot_target' if p['base'].startswith('boot') else 'warm_target'
                choice=selected[family];p['h0']=int(choice['h0']);p['K']=int(choice['K'])
        confirm.update(prefix_selection_sha256=sha256(output),template_sha256=sha256(template),resolved_utc=now())
        dest=ROOT/f'configs/adaptive_{study}.json'
        if dest.exists():raise RuntimeError('Frozen final configuration exists')
        dest.write_text(json.dumps(confirm,indent=2,sort_keys=True)+'\n')
    print(table.to_string(index=False));print(json.dumps(decision,indent=2))
if __name__=='__main__':main()
