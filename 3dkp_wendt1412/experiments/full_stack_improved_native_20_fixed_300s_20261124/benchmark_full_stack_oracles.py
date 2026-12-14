"""Paired oracle substitution in the archived full-bound-stack optimizer."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
ARCHIVE = Path('/Users/admin/.codex/.chatgpt-projects/g-p-693326d3d5b48191a95482a02de185fe/output/exact_3dkp')
DEFAULT = ROOT/'experiments/full_stack_oracles_40_rotations_300s_20261124'


def write(path, obj):
    path = Path(path); tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2)+'\n'); tmp.replace(path)


def load(path):
    with Path(path).open() as f:
        rows = [r for r in csv.reader(f) if r]
    assert rows[0][0].strip() == 'dim'
    return dict(name=Path(path).stem, container=list(map(int, rows[0][1:4])),
                allow_rotations=True, items=[dict(id=r[1].strip(),
                dimensions=list(map(int,r[2:5])), profit=int(r[5]), copies=int(r[6])) for r in rows[1:]])


def modules(out):
    sys.path.insert(0, str(Path(out)/'native'))
    sys.path.insert(0, str(Path(out)/'src'))
    import packing_bounds.exact as exact
    from packing_bounds import prepare
    from direct_packing_class import direct_packing_class_oracle, library
    library()  # Compilation is outside timed optimization, for both methods.
    return exact, prepare, direct_packing_class_oracle


def native_oracle(payload, selected, time_limit=5, seed=0, hints=None):
    from direct_packing_class import packing_class_with_core
    from packing_bounds.exact import validate_packing
    ids = sorted(set(map(int, selected))); stats = {}
    ins = dict(items={i: tuple(payload['items'][i][0]) for i in ids},
               allow_rotations=payload['allow_rotations'])
    answer = packing_class_with_core(ins, ids, payload['container'],
        time_limit=time_limit, seed=seed)
    status, boxes, stats = answer['status'], answer['boxes'], answer['stats']
    packing = None
    if status == 'FEASIBLE':
        packing = [dict(item=b.customer, position=list(b.position), dimensions=list(b.dims)) for b in boxes or []]
        validate_packing(payload, packing, ids)
    return dict(status=status, packing=packing, core=answer['core'],
                proof='Native packing-class infeasibility with certified deletion shrinking',
                native_stats=stats, core_trials=answer['core_trials'])


def solve_one(out, name, method, seconds, destination='runs'):
    out = Path(out); exact, prepare, _ = modules(out)
    data = load(out/'inputs'/(name+'.3kp'))
    data['allow_rotations'] = json.loads((out/'protocol.json').read_text())['rotations']
    original_oracle, original_greedy = exact.packing_oracle, exact.greedy_packing
    oracle_calls = []; initial = []
    def greedy(payload, deadline):
        packing = original_greedy(payload, deadline)
        initial.append(packing)
        return packing
    backend = original_oracle if method=='cp_sat' else native_oracle
    def oracle(payload, selected, time_limit=5, seed=0, hints=None):
        start = time.perf_counter()
        answer = backend(payload, selected, time_limit, seed, hints)
        oracle_calls.append(dict(selected=list(selected), budget=time_limit,
            seconds=time.perf_counter()-start, **answer))
        return answer
    def progress(event):
        write(out/destination/(name+'.status.json'), dict(instance=name, method=method,
              state='running', progress=event))
    write(out/destination/(name+'.status.json'), dict(instance=name, method=method,state='running'))
    try:
        with patch.object(exact,'packing_oracle',oracle), patch.object(exact,'greedy_packing',greedy):
            result = exact.solve_exact(data,time_limit=seconds,stage='full',seed=0,progress=progress)
        assert exact.validate_packing(prepare(data), result['packing']) == result['lower_bound']
        result.update(method=method, initial_packing=initial[0], oracle_records=oracle_calls,
                      input_sha256=hashlib.sha256((out/'inputs'/(name+'.3kp')).read_bytes()).hexdigest())
        if method=='native':
            result['proof']='Integer CP-SAT full-stack master and native packing-class oracle; integer coordinate validation'
        write(out/destination/(name+'.'+method+'.json'),result)
        return result
    except Exception as error:
        write(out/destination/(name+'.status.json'), dict(instance=name,method=method,state='failed',error=repr(error)))
        raise


def pair(out, name, index, seconds):
    methods = ['cp_sat','native'] if index%2==0 else ['native','cp_sat']
    results = [solve_one(out,name,m,seconds) for m in methods]
    assert results[0]['initial_packing'] == results[1]['initial_packing'], name
    for a,b in (results,results[::-1]):
        assert a['lower_bound'] <= b['upper_bound'], (name,'contradictory intervals')
    write(Path(out)/'runs'/(name+'.status.json'),dict(instance=name,state='complete'))


def setup(out, rotations=True, size=40):
    out.mkdir(parents=True,exist_ok=False)
    for folder in ('inputs','native','runs','preflight'): (out/folder).mkdir()
    src = ARCHIVE/'packing-bounds-1.1.0'
    shutil.copytree(src/'src/packing_bounds',out/'src/packing_bounds',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(src/'tests/test_exact.py',out/'preflight/test_exact.py')
    historical=json.loads((ARCHIVE/'environment_300s.json').read_text())
    for name,digest in historical['source_sha256'].items():
        path=out/'src'/Path(name).relative_to('packing-bounds-1.1.0/src')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
    for name in ('direct_packing_class.py','packing_class_oracle.py','native_packing_class.cpp',
                 'metaheuristics.py','rotation_policy.py'):
        shutil.copy(ROOT/name,out/'native'/name)
    paths=sorted((ROOT/'instances/Pisinger_Egeblad_09').glob(f'ep3-{size}-*.3kp'))
    assert len(paths)==20
    for path in paths:shutil.copy(path,out/'inputs'/path.name)
    shutil.copy(Path(__file__),out/Path(__file__).name)
    import ortools,numpy,scipy
    write(out/'protocol.json',dict(instances=[p.stem for p in paths],rotations=rotations,size=size,
        seconds_per_method=300,concurrent_instances=4,solver_workers=1,seed=0,
        full_stack_source=str(src),historical_source_hashes_verified=True,
        versions=dict(ortools=ortools.__version__,numpy=numpy.__version__,scipy=scipy.__version__),
        initialization='Unchanged geometric heuristic, cold starts, no BKS; paired initial layouts checked equal.',
        methods='Only packing_oracle replaced; original CP-SAT supports hints and assumption cores; improved native uses strengthened pruning and time-bounded certified deletion cores, but ignores hints.',
        budget='Unchanged cooperative total budget including heuristic and bound construction; native compilation excluded; actual elapsed times saved.',
        source_sha256={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in out.rglob('*') if p.is_file()}))


def check(out):
    exact, prepare, _ = modules(out)
    spec=importlib.util.spec_from_file_location('archived_exact_tests',out/'preflight/test_exact.py')
    test=importlib.util.module_from_spec(spec);spec.loader.exec_module(test)
    counts={}
    for method in ('cp_sat','native'):
        with patch.object(exact,'packing_oracle',native_oracle if method=='native' else exact.packing_oracle), \
             patch.object(test,'packing_oracle',native_oracle if method=='native' else test.packing_oracle):
            result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(test))
        assert result.wasSuccessful(),method
        counts[method]=result.testsRun
    # Reproduce the archived baseline; the substituted oracle may time out.
    size=json.loads((out/'protocol.json').read_text()).get('size',40)
    target={20:65308,40:141418}[size]
    results=[solve_one(out,f'ep3-{size}-C-C-50',m,20,'preflight') for m in ('cp_sat','native')]
    assert results[0]['status']=='OPTIMAL' and results[0]['lower_bound']==target
    assert results[1]['lower_bound']<=target<=results[1]['upper_bound']
    assert results[0]['initial_packing']==results[1]['initial_packing']
    write(out/'preflight/validation.json',dict(tests=counts,baseline_known_optimum_reproduced=True,
          native_status=results[1]['status'],paired_initial_packings_identical=True))


def collect(out, state):
    rows=[json.loads(p.read_text()) for p in sorted((out/'runs').glob('*.json')) if not p.name.endswith('.status.json')]
    write(out/'results.json',rows)
    write(out/'status.json',dict(state=state,completed_runs=len(rows),total_runs=40,
        updated_utc=datetime.now(timezone.utc).isoformat(),instances=[json.loads(p.read_text()) for p in sorted((out/'runs').glob('*.status.json'))]))
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--prepare-check',action='store_true')
    parser.add_argument('--fixed-orientations',action='store_true',help='Preparation only; execution reads the frozen protocol')
    parser.add_argument('--size',type=int,choices=(20,40),default=40,help='Preparation only; number of boxes per instance')
    args=parser.parse_args();out=args.output.resolve()
    if args.prepare_check:
        setup(out,rotations=not args.fixed_orientations,size=args.size);check(out);return
    assert (out/'preflight/validation.json').exists()
    protocol=json.loads((out/'protocol.json').read_text())
    for name,digest in protocol['source_sha256'].items():
        assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest,name
    assert not list((out/'runs').glob('*.json')),'Refusing to overwrite existing run'
    modules(out)
    collect(out,'running')
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(pair,str(out),name,i,300) for i,name in enumerate(protocol['instances'])}
        while pending:
            finished,pending=wait(pending,timeout=2)
            for future in finished:future.result()
            collect(out,'running')
    rows=collect(out,'complete');summary={}
    for method in ('cp_sat','native'):
        group=[r for r in rows if r['method']==method]
        summary[method]=dict(statuses=dict(Counter(r['status'] for r in group)),
            mean_gap_percent=100*sum(r['gap'] for r in group)/len(group),
            total_seconds=sum(r['seconds'] for r in group),
            oracle_calls=sum(r['stats']['oracle_calls'] for r in group),
            cuts=sum(r['stats']['infeasibility_cuts'] for r in group))
    write(out/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
