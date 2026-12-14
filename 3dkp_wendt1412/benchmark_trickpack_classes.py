"""Replay formerly unresolved trickpack multisets, with all rotations enabled.

Historical certificates are verification labels only; solvers receive items and
container, with no cache, warm starts, or prior verdict. No archive is modified.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import time

from direct_packing_class import direct_packing_class_oracle,library
from packing_class_oracle import validate_witness

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'experiments/scip_remaining44_hour_20261111'
OLD28=ROOT/'experiments/sdp_length28_scip_h100_20261112'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seconds',type=float,default=3)
    parser.add_argument('--long-seconds',type=float,default=30)
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/trickpack_packing_classes_rotations_20261124')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    (out/'inputs').mkdir();(out/'scip').mkdir();snap=out/'source_snapshot';snap.mkdir()
    library() # native compilation excluded from measured search budgets
    hashes={}
    for p in [ROOT/'native_packing_class.cpp',ROOT/'direct_packing_class.py',ROOT/'packing_class_oracle.py',ROOT/'benchmark_trickpack_classes.py',ROOT/'test_packing_class_rotations.py',OLD/'scip_packing.py']:
        data=p.read_bytes();(snap/p.name).write_bytes(data);hashes[str(p)]=hashlib.sha256(data).hexdigest()
    config=json.loads((OLD/'config.json').read_text());shapes=config['shapes']
    jobs=json.loads((OLD/'status.json').read_text())['jobs']
    queries=[]
    for name,job in sorted(jobs.items()):
        raw=json.loads((OLD/(name+'.instance.json')).read_text())
        queries.append(dict(name='L29_'+name,container=raw['container'],shapes=shapes,counts=job['counts'],
                            expected=job['verdict'],historical_seconds=job.get('solve_seconds'),
                            historical_state=job['state'],origin=str(OLD/(name+'.instance.json'))))
    events=[json.loads(line) for line in (OLD28/'events.jsonl').read_text().splitlines()]
    hard=sorted({tuple(e['counts']) for e in events if e['tier_seconds']==300 and e['verdict']=='UNKNOWN'})
    indices=[round(i*(len(hard)-1)/11) for i in range(12)]
    db=sqlite3.connect((OLD28/'certified_packing.sqlite').as_uri()+'?mode=ro',uri=True)
    certificates={}
    for key,good in db.execute('SELECT signature,feasible FROM certificates'):
        version,(C,rot,parts)=json.loads(key)
        if C==[28,18,12] and rot:certificates[tuple((tuple(s),n) for s,n in parts)]=bool(good)
    db.close()
    shapes28=sorted({tuple(sorted(d)) for suffix in 'abcde' for d in json.loads((ROOT/f'instances/TRP/E-n51-28-{suffix}.json').read_text())['items'].values()})
    for index in indices:
        counts=hard[index];key=tuple((s,c) for s,c in zip(shapes28,counts) if c)
        assert key in certificates
        later=next((e for e in reversed(events) if tuple(e['counts'])==counts and e['verdict']!='UNKNOWN'),None)
        queries.append(dict(name=f'L28_holdout_{index:03d}',container=[28,18,12],shapes=shapes28,counts=counts,
                            expected='FEASIBLE' if certificates[key] else 'INFEASIBLE',
                            historical_seconds=None if later is None else later['solve_seconds'],
                            historical_state='certified_later',origin=str(OLD28/'events.jsonl')))
    for q in queries:
        items={}
        for shape,count in zip(q['shapes'],q['counts']):
            for _ in range(count):items[len(items)+1]=tuple(shape)
        q['box_count']=len(items)
        raw={'items':items,'container':q['container'],'allow_rotations':True,'m':1}
        (out/'inputs'/(q['name']+'.json')).write_text(json.dumps(raw,indent=2))
    escalation=[0,9,36,44]
    protocol=dict(queries=queries,screen_seconds=args.seconds,long_seconds=args.long_seconds,
        escalation_query_indices=escalation,rotations=True,workers=1,seed=0,
        caches='read-only verification labels; no certificates or inference supplied to solvers',
        source_sha256=hashes,baseline='Archived SCIP candidate-placement code in .venv-scip',
        budgets='Native full call excluding compilation; SCIP solve budget excludes model setup and process startup; all elapsed times reported',
        historical_correction='Both historical cohorts ultimately resolved; this is a retrospective holdout replay, not newly unresolved SDP work')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    results=[]
    for tier,indices in [(args.seconds,range(len(queries))),(args.long_seconds,escalation)]:
        for index in indices:
            q=queries[index];path=out/'inputs'/(q['name']+'.json')
            raw=json.loads(path.read_text());ins={'items':{int(i):tuple(d) for i,d in raw['items'].items()},'allow_rotations':True}
            for method in (['direct_classes','scip_placements'] if index%2==0 else ['scip_placements','direct_classes']):
                stats={};start=time.monotonic();witness=None
                if method=='direct_classes':
                    verdict,boxes=direct_packing_class_oracle(ins,ins['items'],q['container'],time_limit=tier,workers=1,allow_rotations=True,stats=stats)
                    if boxes:
                        validate_witness(ins,ins['items'],q['container'],boxes,True)
                        witness=[asdict(b) for b in boxes]
                else:
                    target=out/'scip'/f'{q["name"]}_{tier:g}s.json'
                    with (target.with_suffix('.stdout.log')).open('w') as log:
                        subprocess.run([str(ROOT/'.venv-scip/bin/python'),str(snap/'scip_packing.py'),str(path),'--formulation','placements','--seconds',str(tier),'--output',str(target)],check=True,stdout=log,stderr=subprocess.STDOUT)
                    answer=json.loads(target.read_text());verdict=answer['verdict'];stats={k:v for k,v in answer.items() if k!='placements'}
                    witness=answer['placements']
                    if witness:
                        from metaheuristics import Placement
                        boxes=[Placement(b['id'],tuple(b['position']),tuple(b['dims'])) for b in witness]
                        validate_witness(ins,ins['items'],q['container'],boxes,True)
                elapsed=time.monotonic()-start
                assert verdict=='UNKNOWN' or verdict==q['expected'],(q['name'],method,verdict,q['expected'])
                row=dict(query=index,name=q['name'],limit=tier,method=method,verdict=verdict,seconds=elapsed,stats=stats,witness=witness)
                results.append(row);(out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
                print(json.dumps({k:v for k,v in row.items() if k not in ('stats','witness')}),flush=True)
    summary={}
    for tier in (args.seconds,args.long_seconds):
        summary[str(tier)]={}
        for method in ('direct_classes','scip_placements'):
            rows=[r for r in results if r['limit']==tier and r['method']==method]
            summary[str(tier)][method]=dict(counts=dict(Counter(r['verdict'] for r in rows)),elapsed_seconds=sum(r['seconds'] for r in rows))
    # Retrospective implication coverage only within this frozen sample, with
    # container and orientation policy held equal. No historical seed labels.
    coverage={}
    for method in ('direct_classes','scip_placements'):
        proved=[r for r in results if r['method']==method and r['verdict']!='UNKNOWN']
        covered=set()
        for r in proved:
            source=queries[r['query']]
            for i,target in enumerate(queries):
                if source['container']!=target['container']:continue
                a,b=source['counts'],target['counts']
                if ((r['verdict']=='INFEASIBLE' and all(x<=y for x,y in zip(a,b))) or
                    (r['verdict']=='FEASIBLE' and all(x>=y for x,y in zip(a,b)))):covered.add(i)
        coverage[method]=sorted(covered)
    summary['inferred_sample_coverage']=coverage
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for method,color in [('direct_classes','tab:orange'),('scip_placements','tab:blue')]:
        rows=[r for r in results if r['limit']==args.seconds and r['method']==method]
        axes[0].plot([r['query']+1 for r in rows],[r['seconds'] for r in rows],'.',label=method,color=color)
        for r in rows:
            if r['verdict']=='INFEASIBLE':axes[0].plot(r['query']+1,r['seconds'],'o',fillstyle='none',color=color,markersize=9)
        rows=[r for r in results if r['limit']==args.long_seconds and r['method']==method]
        axes[1].plot(range(len(rows)),[r['seconds'] for r in rows],'o-',label=method,color=color)
    axes[0].axvline(44.5,color='gray',linestyle='--');axes[0].set(xlabel='Frozen query (1–44: L29; 45–56: L28)',ylabel='Elapsed seconds',title=f'{args.seconds:g}s screen (ring = proof)')
    axes[1].set_xticks(range(4),[queries[i]['name'] for i in escalation],rotation=25,ha='right')
    axes[1].set(ylabel='Elapsed seconds',title=f'{args.long_seconds:g}s follow-up');axes[0].legend();fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160)
    print(json.dumps({'complete':True,'summary':summary}),flush=True)

if __name__=='__main__':main()
