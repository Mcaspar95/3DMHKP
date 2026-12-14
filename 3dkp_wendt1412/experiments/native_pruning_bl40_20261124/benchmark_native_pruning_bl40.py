"""BL40 full-stack comparison plus two certified infeasible core workloads."""
import importlib.util
import json
import hashlib
import shutil
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait
from unittest.mock import patch
import multiprocessing

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'experiments/full_stack_oracles_40_rotations_300s_20261124'
OUT=ROOT/'experiments/native_pruning_bl40_20261124'


def save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def module(out,method):
    spec=importlib.util.spec_from_file_location('direct_'+method,out/method/'direct_packing_class.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.library();return mod


def job(folder,case,index):
    out=Path(folder);sys.path.insert(0,str(out/'new_native'));sys.path.insert(0,str(out/'src'))
    import packing_bounds.exact as exact
    from packing_bounds import prepare
    data=json.loads((out/'inputs'/(case+'.json')).read_text());payload=prepare(data['instance'])
    original=exact.packing_oracle;records=[]
    methods=['cp_sat','old_native','new_native']
    methods=methods[index%3:]+methods[:index%3]
    initial=[]
    for method in methods:
        mod=None if method=='cp_sat' else module(out,method)
        calls=[]
        def oracle(p,selected,time_limit=5,seed=0,hints=None):
            start=time.perf_counter();ids=sorted(selected)
            if mod is None:answer=original(p,ids,time_limit,seed,hints)
            else:
                ins={'items':{i:tuple(p['items'][i][0]) for i in ids},'allow_rotations':p['allow_rotations']}
                if method=='new_native':
                    r=mod.packing_class_with_core(ins,ids,p['container'],time_limit=time_limit,seed=seed)
                    status,boxes,stats=r['status'],r['boxes'],r['stats'];core=r['core'];trials=r['core_trials']
                else:
                    stats={};status,boxes=mod.direct_packing_class_oracle(ins,ids,p['container'],time_limit=time_limit,seed=seed,stats=stats)
                    core=ids if status=='INFEASIBLE' else [];trials=[]
                packing=None if boxes is None else [dict(item=b.customer,position=list(b.position),dimensions=list(b.dims)) for b in boxes]
                if status=='FEASIBLE':exact.validate_packing(p,packing,ids)
                answer=dict(status=status,packing=packing,core=core,proof=method+' certified infeasibility',stats=stats,core_trials=trials)
            calls.append(dict(selected=ids,seconds=time.perf_counter()-start,**answer))
            return answer
        def progress(event):save(out/'runs'/(case+'.status.json'),dict(case=case,method=method,state='running',progress=event))
        progress({});start=time.perf_counter()
        if data['mode']=='optimization':
            original_greedy=exact.greedy_packing;seed_layout=[]
            def greedy(p,deadline):
                result=original_greedy(p,deadline);seed_layout.append(result);return result
            with patch.object(exact,'packing_oracle',oracle),patch.object(exact,'greedy_packing',greedy):
                result=exact.solve_exact(data['instance'],time_limit=300,stage='full',seed=0,progress=progress)
            assert exact.validate_packing(payload,result['packing'])==result['lower_bound']
            assert result['lower_bound']<=45331<=result['upper_bound']
            initial.append(seed_layout[0]);result['initial_packing']=seed_layout[0]
            result['proof']='Full-stack CP-SAT master with '+method+' oracle; integer geometry validation'
        else:
            result=oracle(payload,range(len(payload['items'])),30)
            assert result['status'] in ('INFEASIBLE','UNKNOWN')
            if result['status']=='INFEASIBLE':
                # Independently recheck returned core with CP-SAT, outside timing.
                verify_start=time.perf_counter()
                check=original(payload,result['core'],30)
                result['core_verification']=dict(status=check['status'],seconds=time.perf_counter()-verify_start)
                assert check['status']!='FEASIBLE'
        elapsed=time.perf_counter()-start
        row=dict(case=case,method=method,mode=data['mode'],elapsed_including_core_validation=elapsed,
                 result=result,oracle_records=calls)
        save(out/'runs'/(case+'.'+method+'.json'),row);records.append(row)
        print(case,method,result['status'],result.get('lower_bound'),result.get('upper_bound'),flush=True)
    if initial:assert all(x==initial[0] for x in initial)
    save(out/'runs'/(case+'.status.json'),dict(case=case,state='complete'))


def main():
    out=OUT;out.mkdir(exist_ok=False);(out/'inputs').mkdir();(out/'runs').mkdir()
    shutil.copytree(OLD/'src',out/'src',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(OLD/'native',out/'old_native',ignore=shutil.ignore_patterns('__pycache__'))
    (out/'new_native').mkdir()
    for name in ('native_packing_class.cpp','direct_packing_class.py','packing_class_oracle.py','metaheuristics.py','rotation_policy.py','test_native_pruning_cores.py'):
        shutil.copy(ROOT/name,out/'new_native'/name)
    shutil.copy(__file__,out/Path(__file__).name)
    raw=json.loads((ROOT/'instances/BL40.json').read_text())
    for rotate in (False,True):
        ins=dict(name='BL40',container=raw['containers']['1'],allow_rotations=rotate,
            items=[dict(id=i,dimensions=d,profit=raw['revenues'][i]) for i,d in raw['items'].items()])
        save(out/'inputs'/('BL40_'+('rotations' if rotate else 'fixed')+'.json'),dict(instance=ins,mode='optimization'))
    import csv
    for suffix in ('C-R-50','C-R-90'):
        name='ep3-40-'+suffix
        old=json.loads((OLD/'runs'/(name+'.cp_sat.json')).read_text())
        selected=next(r['selected'] for r in old['oracle_records'] if r['status']=='INFEASIBLE')
        with (OLD/'inputs'/(name+'.3kp')).open() as f:rows=[r for r in csv.reader(f) if r]
        ins=dict(name=name+'_failed_selection',container=list(map(int,rows[0][1:4])),allow_rotations=True,
            items=[dict(dimensions=list(map(int,r[2:5])),profit=int(r[5]),copies=int(r[6])) for r in rows[1:]])
        sys.path.insert(0,str(out/'src'));from packing_bounds import prepare
        prepared=prepare(ins);ins['items']=[dict(dimensions=prepared['items'][i][0],profit=prepared['items'][i][1]) for i in selected]
        save(out/'inputs'/(name+'_core.json'),dict(instance=ins,mode='oracle',source_selection=selected))
    cases=['BL40_fixed','BL40_rotations','ep3-40-C-R-50_core','ep3-40-C-R-90_core']
    save(out/'protocol.json',dict(cases=cases,workers_per_solver=1,concurrent_jobs=4,seed=0,
        optimization_seconds=300,core_case_seconds=30,rotations='Both policies on BL40; rotations on for Egeblad core cases',
        initialization='Cold full-stack heuristic, no saved BKS; identical initial layouts asserted',
        changes='Comparability-based weighted cliques; symmetry-orbit augmentation; mixed floor scales at orientation roots; identity-based knapsack lifting at graph depths <=5, capacity <=10000; certified deletion core shrinking',
        limitations='Finite scale family, at most two lifting passes; no initial box-type clique fixing; no conflict learning or hint use. Core shrinking is time-bounded, not guaranteed minimal.',
        source_sha256={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}))
    def collect(state):
        rows=[json.loads(p.read_text()) for p in sorted((out/'runs').glob('*.json')) if not p.name.endswith('.status.json')]
        save(out/'results.json',rows);save(out/'status.json',dict(state=state,completed=len(rows),total=12,instances=[json.loads(p.read_text()) for p in sorted((out/'runs').glob('*.status.json'))]))
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(job,str(out),case,i) for i,case in enumerate(cases)}
        while pending:
            done,pending=wait(pending,timeout=2)
            for f in done:f.result()
            collect('running')
    collect('complete')


if __name__=='__main__':main()
