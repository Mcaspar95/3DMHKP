"""Validate collected/local results and build an auditable 20-instance summary."""
import csv, hashlib, json, shutil, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REMOTE=Path(__file__).resolve().parent
LOCAL=ROOT/'experiments/integrated_60_warm_10800s_restart_20261128'
BASE=ROOT/'experiments/integrated_60_fixed_3600s_20261127'
OUT=ROOT/'experiments/ep3_60_consolidated_20261128'
sys.path.insert(0,str(REMOTE/'src'))
from packing_bounds import exact

def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p,name):
    with p.open() as f:r=list(csv.reader(f))
    return exact.prepare(dict(name=name,container=list(map(int,r[0][1:4])),allow_rotations=False,
        items=[dict(id=a[1],dimensions=list(map(int,a[2:5])),profit=int(a[5]),copies=int(a[6])) for a in r[1:] if a]))

def main():
    OUT.mkdir(exist_ok=True)
    checks=[]
    remote_hashes={'results.json':'1cd9bbcac30fbeb2aac9a330afe6ab6c2ac0cf080b65386c6c70f62b1d76fa5e',
      'status.json':'f14c460ee19f529d8bfffdf6c0abbd87b1ff1b3fdde466848b2fad97438fe685',
      'summary.json':'a860b44461d420a01bdd38a78213c66dcaa8b2c915afff25aef4494bc73ff6f2'}
    for rel,value in remote_hashes.items():assert sha(REMOTE/rel)==value,rel
    for folder in (REMOTE,LOCAL,BASE):
        protocol=read(folder/'protocol.json')
        assert protocol['rotations'] is False and protocol['solver_workers']==1
        for rel,value in protocol['sources'].items():assert sha(folder/rel)==value,(folder,rel)
    for rel,value in read(REMOTE/'manifest.json').items():assert sha(REMOTE/rel)==value,rel
    assert read(REMOTE/'status.json')['state']=='complete'
    baseline={r['name']:r for r in read(BASE/'results.json')}
    latest={}
    for folder,host,count in ((LOCAL,'Local',8),(REMOTE,'Mac mini',9)):
        results=read(folder/'results.json');assert len(results)==count
        for r in results:
            name=r['name'];assert name not in latest
            assert r==read(folder/'runs'/f'{name}.integrated.json')
            assert sha(folder/'inputs'/f'{name}.3kp')==sha(BASE/'inputs'/f'{name}.3kp')
            payload=load(folder/'inputs'/f'{name}.3kp',name)
            assert exact.validate_packing(payload,r['packing'])==r['lower_bound']<=r['upper_bound']
            seed=read(folder/'resume'/f'{name}.json')
            assert exact.validate_packing(payload,seed['packing'])==seed['lower_bound']
            assert seed['lower_bound']==r['start_lower_bound']<=r['lower_bound']
            assert seed['upper_bound']==r['start_upper_bound']>=r['upper_bound']
            assert r['lower_bound']>=baseline[name]['lower_bound']
            assert r['upper_bound']<=baseline[name]['upper_bound']
            latest[name]=dict(r,host=host,source=str((folder/'runs'/f'{name}.integrated.json').relative_to(ROOT)),
                baseline_lower=baseline[name]['lower_bound'],baseline_upper=baseline[name]['upper_bound'],earlier_optimum=False)
            checks.append(dict(name=name,host=host,packing_valid=True,input_matches_baseline=True,
                               result_sha256=sha(folder/'runs'/f'{name}.integrated.json')))
    assert len(latest)==17
    for name,r in baseline.items():
        if name in latest:continue
        assert r['status']=='OPTIMAL' and r['lower_bound']==r['upper_bound']
        payload=load(BASE/'inputs'/f'{name}.3kp',name)
        assert exact.validate_packing(payload,r['packing'])==r['lower_bound']
        latest[name]=dict(r,host='Earlier',earlier_optimum=True,baseline_lower=r['lower_bound'],baseline_upper=r['upper_bound'],
                         source=str((BASE/'runs'/f'{name}.integrated.json').relative_to(ROOT)))
    assert len(latest)==20
    paper_source=Path('/Users/admin/.codex/.chatgpt-projects/g-p-693326d3d5b48191a95482a02de185fe/output/egeblad09_3d_bounds/paper_table8.json')
    paper=read(paper_source);shutil.copy2(paper_source,OUT/'paper_table8.json')
    rows=[latest[name] for name in sorted(latest)]
    for r in rows:
        r['paper_best']=paper[r['name']]['best'];r['paper_upper']=paper[r['name']]['bound']
        r['gap']=(r['upper_bound']-r['lower_bound'])/r['lower_bound']
    summary=dict(total=20,optimal=sum(r['lower_bound']==r['upper_bound'] for r in rows),
        improved_over_paper=sum(r['lower_bound']>r['paper_best'] for r in rows),
        matched_paper=sum(r['lower_bound']==r['paper_best'] for r in rows),
        below_paper=sum(r['lower_bound']<r['paper_best'] for r in rows),
        upper_improved_over_paper=sum(r['upper_bound']<r['paper_upper'] for r in rows),
        upper_matched_paper=sum(r['upper_bound']==r['paper_upper'] for r in rows),
        mean_gap_percent=100*sum(r['gap'] for r in rows)/20,
        baseline_mean_gap_percent=100*sum(r['gap'] for r in baseline.values())/20,
        packings_improved_over_one_hour=sum(r['lower_bound']>r['baseline_lower'] for r in rows),
        upper_improved_over_one_hour=sum(r['upper_bound']<r['baseline_upper'] for r in rows),
        continuation_packing_improvements=sum(r['lower_bound']>r['start_lower_bound'] for r in rows if not r['earlier_optimum']),
        remote_packing_improvements=sum(r['lower_bound']>r['start_lower_bound'] for r in rows if r['host']=='Mac mini'),
        remote_upper_improvements=sum(r['upper_bound']<r['start_upper_bound'] for r in rows if r['host']=='Mac mini'),
        remote_completion_utc=read(REMOTE/'status.json')['updated_utc'])
    write(OUT/'results.json',rows);write(OUT/'summary.json',summary)
    write(OUT/'validation.json',dict(validated_utc=datetime.now(timezone.utc).isoformat(),remote_checksums=remote_hashes,
        source_manifests_match=True,all_final_packings_valid=True,total_final_packings=20,
        runtime_note='Latest continuation duration only, or original proof time for earlier optima. Prior and interrupted computation excluded.',
        upper_bound_note='Upper bounds are solver-reported and inherited certified bounds; packing validation checks primal feasibility.',checks=checks))
    print(json.dumps(summary,indent=2))
    for r in rows:print(r['name'],r['host'],r['lower_bound'],r['upper_bound'],f"gap={100*r['gap']:.2f}%")

if __name__=='__main__':main()
