"""Validate both phase packings, scalar-only transfer and the total budget."""
import hashlib
import json
from fractions import Fraction
import sys
from run import HERE,PREVIOUS,NAME,digest,load,write
sys.path.insert(0,str(HERE/'src'))
from packing_bounds import prepare_instance,box_rows,_dependencies
from packing_geometry import validate_packing
from packing_integrated import geometry_model,_problem_fingerprint
from packing_bound_stack import build

def state_at(es,limit,field='elapsed'):
    e=[e for e in es if e[field]<=limit+1e-6][-1]
    return dict(lower=e['lower_bound'],upper=e['upper_bound'],gap=(e['upper_bound']-e['lower_bound'])/max(1,e['lower_bound']))

def main():
    protocol=json.loads((HERE/'protocol.json').read_text());r=json.loads((HERE/'result.json').read_text())
    baselines=json.loads((HERE/'baselines.json').read_text())
    for f,h in protocol['sources'].items():assert digest(HERE/'src'/f)==h
    assert digest(HERE/'input.3kp')==protocol['input_sha256']
    assert digest(HERE/'start.json')==protocol['start_file_sha256']
    assert digest(HERE/'run.py')==protocol['runner_sha256']
    assert digest(HERE/'baselines.json')==protocol['baselines_sha256']
    assert digest(PREVIOUS/'all_results.json')==protocol['previous_results_sha256']
    payload=prepare_instance(load());start=json.loads((HERE/'start.json').read_text())['packing']
    start_hash=hashlib.sha256(json.dumps(start,sort_keys=True).encode()).hexdigest()
    initial=validate_packing(payload,start)
    first,second=r['stages']['enhanced'],r['stages']['v1']
    assert second is not None
    for result in (r,first,second):
        assert result['initial_packing_sha256']==start_hash and result['initial_lower']==initial
        assert result['problem_sha256']==_problem_fingerprint(payload)
        assert result['rotations'] and result['stats']['workers']==1 and result['stats']['seed']==0
        assert validate_packing(payload,result['packing'])==result['lower_bound']<=result['upper_bound']
    assert r['budget_seconds']==3600 and r['seconds']<=3602
    assert first['seconds']<=60.5 and first['budget_seconds']<=60
    assert first['seconds']+second['budget_seconds']<=3600+.1
    assert first['seconds']+second['seconds']<=r['seconds']+.01
    assert r['lower_bound']==max(first['lower_bound'],second['lower_bound'])
    assert r['upper_bound']==min(first['upper_bound'],second['upper_bound'])
    assert first['stats']['solver_seconds']>0 and first['stats']['raw_status'] in ('FEASIBLE','UNKNOWN','OPTIMAL')
    lp=int(Fraction(*first['stats']['bound_metadata']['candidates']['exact_lp_upper']))
    assert first['upper_bound']<lp,'This experiment must transfer a stronger CP search bound, not just the LP cap'
    assert any(e['event']=='bound' and e['upper_bound']==first['upper_bound'] for e in first['events'])
    transfer=second['stats']['search_bound_transfer']
    assert transfer['transferred_upper']==transfer['source_upper']==first['upper_bound']
    assert transfer['source_problem_sha256']==first['problem_sha256']
    assert second['variant']=='v1' and second['stats']['bound_metadata']['stage']=='full'
    assert 'candidates' not in second['stats']['bound_metadata'] and 'auxiliary_candidates' not in second['stats']['bound_metadata']
    assert r['stats']['incumbent_transferred'] is False and r['stats']['v1_uses_original_start']
    _dependencies();C=payload['container'];items=payload['items']
    _,A,b,_=build(C,items,True,'full');_,_,owners,dims,_=box_rows(C,items,True)
    old=next(q for q in baselines if q['variant']=='v1')
    assert second['stats']['rows']==old['stats']['rows']==A.shape[0]
    for cap,target in ((transfer['previous_upper'],old),(first['upper_bound'],second)):
        model,*_=geometry_model(payload,A,b,owners,dims,start,initial,cap)
        assert hashlib.sha256(str(model.proto).encode()).hexdigest()==target['stats']['model_sha256']
        del model
    events=[json.loads(s) for s in (HERE/'events.jsonl').read_text().splitlines()]
    for a,z in zip(events,events[1:]):
        assert z['elapsed']>=a['elapsed'] and z['process_cpu_seconds']>=a['process_cpu_seconds']
        assert z['lower_bound']>=a['lower_bound'] and z['upper_bound']<=a['upper_bound']
    second_initial=next(e for e in events if e['phase']=='v1' and e['event']=='initial')
    assert second_initial['phase_lower_bound']==initial
    assert second_initial['phase_upper_bound']==first['upper_bound']
    traces={'search_handoff':events};hashes={}
    for q in baselines:
        assert q['initial_packing_sha256']==start_hash and q['budget_seconds']==3600 and q['stats']['workers']==1
        path=PREVIOUS/(NAME+'_'+q['variant']+'.events.jsonl')
        traces[q['variant']]=[json.loads(s) for s in path.read_text().splitlines()]
        hashes[q['variant']]=digest(path)
    common_cpu=min(es[-1]['process_cpu_seconds'] for es in traces.values())
    final={q['variant']:dict(lower=q['lower_bound'],upper=q['upper_bound'],gap=q['gap'],status=q['status'],seconds=q['seconds'],cpu_seconds=q['process_cpu_seconds']) for q in [*baselines,r]}
    full=next(q for q in baselines if q['variant']=='enhanced')
    out=dict(passed=True,validated_phase_and_final_packings=3,same_initial_packing=True,workers=1,
        total_seconds=r['seconds'],probe_seconds=first['seconds'],v1_seconds=second['seconds'],
        probe_setup_seconds=first['stats']['setup_seconds'],probe_search_seconds=first['stats']['solver_seconds'],
        v1_setup_seconds=second['stats']['setup_seconds'],v1_search_seconds=second['stats']['solver_seconds'],
        lp_upper=lp,transferred_cp_upper=first['upper_bound'],previous_v1_upper=transfer['previous_upper'],
        v1_rows=A.shape[0],enhanced_rows=first['stats']['rows'],v1_model_is_old_model_with_new_scalar=True,
        enhanced_probe_model_matches_prior_full=first['stats']['model_sha256']==full['stats']['model_sha256'],
        final=final,baseline_trajectory_hashes=hashes,
        checkpoints={str(t):{v:state_at(es,t) for v,es in traces.items()} for t in (60,120,300,900,1800,3600)},
        common_total_cpu_seconds=common_cpu,
        at_common_total_cpu={v:state_at(es,common_cpu,'process_cpu_seconds') for v,es in traces.items()},
        full_batch_started=False,
        limitations='One seed/run on the local host. Baselines from the prior day used different concurrency. Matched total CPU includes both phases and all setup; it is diagnostic, not an independent rerun.')
    write(HERE/'analysis.json',out);print(json.dumps(out,indent=2))

if __name__=='__main__':main()
