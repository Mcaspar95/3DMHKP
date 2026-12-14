"""Verify collected miniM4 evidence and prepare all three final report tables."""
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(name):
    return json.loads((HERE/name).read_text())


def write(name, value):
    (HERE/name).write_text(json.dumps(value, indent=2)+'\n')


def instance(name):
    with (HERE/'inputs'/f'{name}.3kp').open() as f:
        records = list(csv.reader(f))
    C = tuple(map(int,records[0][1:4]))
    items = []
    for r in records[1:]:
        if not r:continue
        d=tuple(map(int,r[2:5]));p=int(r[5]);copies=int(r[6])
        if all(s<=c for s,c in zip(sorted(d),sorted(C))):
            items.extend([(d,p)]*copies)
    return C,items


def check_packing(C, items, placements):
    # Independently implemented from the raw input; no solver code is imported.
    seen=set();profit=0
    for q in placements:
        i=q['item'];x=q['position'];d=q['dimensions']
        assert type(i) is int and 0<=i<len(items) and i not in seen
        assert len(x)==len(d)==3 and all(type(v) is int for v in x+d)
        assert sorted(d)==sorted(items[i][0])
        assert all(0<=x[k] and x[k]+d[k]<=C[k] for k in range(3))
        seen.add(i);profit+=items[i][1]
    for a,b in itertools.combinations(placements,2):
        assert any(a['position'][k]+a['dimensions'][k]<=b['position'][k]
                   or b['position'][k]+b['dimensions'][k]<=a['position'][k] for k in range(3))
    return profit


def main():
    collection=read('collection.json');manifest=read('manifest.json')
    for name,digest in collection['sha256'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest,name
    for name,digest in manifest.items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest,name
    status=read('status.json');assert status['state']=='complete' and status['completed_runs']==60
    assert all(r['state']=='complete' for r in status['instances'])
    results=sorted(read('results.json'),key=lambda r:r['name'])
    expected={p.stem for p in (HERE/'inputs').glob('*.3kp')}
    assert len(results)==len(expected)==len({r['name'] for r in results})==60
    assert {r['name'] for r in results}==expected
    paper_path=ROOT/'experiments/ep3_60_consolidated_20261128/paper_table8.json'
    paper=json.loads(paper_path.read_text());write('paper_table8.json',paper)
    rows=[]
    for r in results:
        name=r['name'];n=int(name.split('-')[1]);C,items=instance(name)
        assert r==read(f'runs/{name}.integrated.json')
        assert r['rotations'] and r['solver_workers']==1 and r['seed']==0 and r['validated']
        assert r['status'] in ('OPTIMAL','TIME_LIMIT')
        assert check_packing(C,items,r['packing'])==r['lower_bound']
        initial=check_packing(C,items,r['initial_packing'])
        assert initial<=r['lower_bound']<=r['upper_bound']
        assert (r['status']=='OPTIMAL')==(r['lower_bound']==r['upper_bound'])
        gap=100*(r['upper_bound']-r['lower_bound'])/r['lower_bound']
        assert math.isclose(gap,100*r['gap'],abs_tol=1e-9)
        rows.append(dict(name=name,n=n,paper_best=paper[name]['best'],paper_upper=paper[name]['bound'],
            lower_bound=r['lower_bound'],upper_bound=r['upper_bound'],gap_percent=gap,status=r['status'],
            seconds=r['seconds'],initial_profit=initial,packed_items=len(r['packing']),
            generated_bound_rows=r['stats']['generated_bound_rows'],
            orientation_variables=r['stats']['orientation_variables'],completed_utc=r['completed_utc']))
    summary={}
    for n in (20,40,60):
        own=[r for r in rows if r['n']==n];assert len(own)==20
        remaining=[r for r in own if r['status']=='TIME_LIMIT']
        summary[str(n)]=dict(completed=20,optimal=sum(r['status']=='OPTIMAL' for r in own),
            time_limit=len(remaining),mean_gap_percent=statistics.mean(r['gap_percent'] for r in own),
            median_gap_percent=statistics.median(r['gap_percent'] for r in own),
            max_gap_case=max(own,key=lambda r:r['gap_percent'])['name'],
            max_gap_percent=max(r['gap_percent'] for r in own),
            smallest_open_gap_case=min(remaining,key=lambda r:r['gap_percent'])['name'],
            smallest_open_gap_percent=min(r['gap_percent'] for r in remaining),
            seconds_total=sum(r['seconds'] for r in own),
            completed_utc=read(f'phase_{n}_complete.json')['completed_utc'])
        old=read('summary.json')[str(n)]
        assert summary[str(n)]['optimal']==old['optimal']
        assert math.isclose(summary[str(n)]['mean_gap_percent'],old['mean_gap_percent'],abs_tol=1e-9)
        write(f'report_rows_{n}.json',own)
    validation=dict(passed=True,downloaded_files_verified=len(collection['sha256']),
        manifest_files_verified=len(manifest),final_packings_validated=60,initial_packings_validated=60,
        result_files_reconciled=60,remote_summary_reconciled=True,
        historical_table_source=str(paper_path.relative_to(ROOT)),
        historical_table_sha256=hashlib.sha256(paper_path.read_bytes()).hexdigest(),
        note='Feasibility and objective values revalidated locally; CP-SAT upper-bound proofs are not independently rerun.')
    write('report_rows.json',rows);write('report_summary.json',summary);write('validation.json',validation)
    with (HERE/'report_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(summary=summary,validation=validation),indent=2))


if __name__=='__main__':main()
