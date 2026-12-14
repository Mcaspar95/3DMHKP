"""Check scalar certificates, packing validity, model identity and paired progress."""
from fractions import Fraction
import hashlib
import json
import sys
import numpy as np
from scipy.sparse import load_npz
from run import HERE,ROOT,PILOT,PREVIOUS,JOBS,digest,load,write
sys.path.insert(0,str(HERE/'src'))
from packing_geometry import validate_packing
from packing_bounds import prepare_instance

def state_at(events,limit,field):
    e=[e for e in events if e[field]<=limit+1e-6][-1]
    return dict(lower=e['lower_bound'],upper=e['upper_bound'],gap=(e['upper_bound']-e['lower_bound'])/max(1,e['lower_bound']))

def main():
    protocol=json.loads((HERE/'protocol.json').read_text());results=json.loads((HERE/'results.json').read_text())
    extension=json.loads((HERE/'control_extension.json').read_text())
    assert 'completed_utc' in extension
    assert extension['sources']==protocol['sources'] and extension['runner_sha256']==protocol['runner_sha256']
    results.append(json.loads((HERE/'ep3-20-F-C-50_enhanced.json').read_text()))
    previous=json.loads((PREVIOUS/'results.json').read_text());old_protocol=json.loads((PREVIOUS/'protocol.json').read_text())
    pilot_protocol=json.loads((PILOT/'protocol.json').read_text())
    assert len(results)==5 and {(r['name'],r['variant']) for r in results}==set(JOBS)|{('ep3-20-F-C-50','enhanced')}
    assert digest(HERE/'run.py')==protocol['runner_sha256']
    assert digest(PREVIOUS/'results.json')==protocol['previous_results_sha256']
    for f,h in protocol['sources'].items():
        assert digest(HERE/'src'/f)==h
        if f!='packing_integrated.py':assert h==old_protocol['sources'][f]
    for key in ('python','ortools','highs','numpy','scipy','host'):
        assert protocol[key]==old_protocol[key]
    certs=0;allrows=[]
    for r in results:
        name=r['name'];key=name+'_'+r['variant'];payload=prepare_instance(load(name))
        assert digest(HERE/'inputs'/(name+'.3kp'))==protocol['inputs'][name]==pilot_protocol['inputs'][name]
        assert digest(HERE/(name+'_start.json'))==protocol['starts'][name]
        assert validate_packing(payload,r['packing'])==r['lower_bound']<=r['upper_bound']
        assert r['stats']['workers']==1 and r['stats']['seed']==0 and r['budget_seconds']==3600 and r['rotations']
        assert r['seconds']<=3602
        start=json.loads((HERE/(name+'_start.json')).read_text())
        assert validate_packing(payload,start['packing'])==r['initial_lower']
        assert hashlib.sha256(json.dumps(start['packing'],sort_keys=True).encode()).hexdigest()==r['initial_packing_sha256']
        if r['status']=='OPTIMAL':assert r['lower_bound']==r['upper_bound']
        if r['variant']=='hybrid':
            A=load_npz(HERE/(key+'.A.npz'));v=np.load(HERE/(key+'.vectors.npz'));b,p=v['b'],v['p']
            assert np.all(A.data==np.floor(A.data)) and np.all(b==np.floor(b)) and np.all(b>0)
            meta=r['stats']['bound_metadata']['auxiliary_candidates'];cert=meta['root_lp_certificate']
            residual=[Fraction(float(q)) for q in p];value=Fraction(0)
            for row,num,den in cert['multipliers']:
                assert 0<=row<A.shape[0];lam=Fraction(num,den);assert lam>=0;value+=lam
                lo,hi=A.indptr[row:row+2]
                for j,a in zip(A.indices[lo:hi],A.data[lo:hi]):residual[int(j)]-=lam*int(a)/int(b[row])
            value+=sum(max(Fraction(0),q) for q in residual)
            assert [value.numerator,value.denominator]==cert['exact_bound']==meta['exact_lp_upper']
            t=r['stats']['bound_transfer']
            assert t['transferred_upper']==min(t['previous_upper'],value.numerator//value.denominator)
            assert r['stats']['rows']==t['cp_rows'] and t['auxiliary_rows']==A.shape[0]
            assert t['discarded_extra_rows']==t['auxiliary_rows']-t['cp_rows']
            certs+=1
        allrows.append(r)
    pairs=[]
    for hybrid in (r for r in results if r['variant']=='hybrid'):
        name=hybrid['name'];current=[r for r in results if r['name']==name and r['variant']=='v1']
        baseline=current[0] if current else next(r for r in previous if r['name']==name and r['variant']=='v1')
        assert baseline['initial_packing_sha256']==hybrid['initial_packing_sha256']
        assert baseline['stats']['rows']==hybrid['stats']['rows']
        identity=baseline['stats']['model_sha256']==hybrid['stats']['model_sha256']
        transfer=hybrid['stats']['bound_transfer']
        if not transfer['improved']:assert identity,'Unexpected CP-SAT model change without scalar improvement'
        else:
            assert not identity
            # Rebuild the v1 model with only its scalar cap replaced; match the actual hybrid proto.
            from packing_bound_stack import build
            from packing_bounds import box_rows,_dependencies
            from packing_integrated import geometry_model
            _dependencies()
            payload=prepare_instance(load(name));C=payload['container'];items=payload['items']
            _,A,b,_=build(C,items,True,'full')
            _,_,owners,dims,_=box_rows(C,items,True)
            initial=json.loads((HERE/(name+'_start.json')).read_text())['packing']
            model,*_=geometry_model(payload,A,b,owners,dims,initial,hybrid['initial_lower'],transfer['transferred_upper'])
            assert hashlib.sha256(str(model.proto).encode()).hexdigest()==hybrid['stats']['model_sha256']
            del model
        basefolder=HERE if current else PREVIOUS
        events={'v1':[json.loads(s) for s in (basefolder/(name+'_v1.events.jsonl')).read_text().splitlines()],
                'hybrid':[json.loads(s) for s in (HERE/(name+'_hybrid.events.jsonl')).read_text().splitlines()]}
        starts={v:next(e for e in es if e['event']=='solve_started') for v,es in events.items()}
        records={'v1':baseline,'hybrid':hybrid}
        checks={}
        for clock,field in [('wall','elapsed'),('cpu','process_cpu_seconds')]:
            common=min(es[-1][field]-starts[v][field] for v,es in events.items())
            checks[clock]=dict(common_search_seconds=common,states={v:state_at(es,starts[v][field]+common,field) for v,es in events.items()})
        pairs.append(dict(name=name,contemporary_baseline=bool(current),identical_cp_model=identity,
            transfer=transfer,comparisons=checks,
            final={v:dict(lower=r['lower_bound'],upper=r['upper_bound'],gap=r['gap'],status=r['status'],
                setup_seconds=r['stats']['setup_seconds'],search_seconds=r['stats']['solver_seconds'],
                model_rows=r['stats']['rows'],cpu_seconds=r['process_cpu_seconds']) for v,r in records.items()},
            checkpoints={str(t):{v:state_at(es,t,'elapsed') for v,es in events.items()} for t in (60,300,900,1800,3600)}))
    control={r['variant']:r for r in results if r['name']=='ep3-20-F-C-50'}
    assert len({r['initial_packing_sha256'] for r in control.values()})==1
    trajectories={v:[json.loads(line) for line in (HERE/('ep3-20-F-C-50_'+v+'.events.jsonl')).read_text().splitlines()] for v in control}
    beginnings={v:next(e for e in es if e['event']=='solve_started') for v,es in trajectories.items()}
    matched={}
    for clock,field in [('wall','elapsed'),('cpu','process_cpu_seconds')]:
        common=min(es[-1][field]-beginnings[v][field] for v,es in trajectories.items())
        matched[clock]=dict(common_search_seconds=common,states={v:state_at(es,beginnings[v][field]+common,field) for v,es in trajectories.items()})
    positive=dict(final={v:dict(lower=r['lower_bound'],upper=r['upper_bound'],gap=r['gap'],status=r['status']) for v,r in control.items()},
                  matched_search=matched,
                  checkpoints={str(t):{v:state_at(es,t,'elapsed') for v,es in trajectories.items()} for t in (60,300,900,1800,3600)},
                  limitation='v1/hybrid were concurrent; full enhanced ran afterward. Matched CPU slices are diagnostic, not a randomized repeat.')
    h=control['hybrid']
    dominance=next((e for e in trajectories['enhanced'] if e['lower_bound']>=h['lower_bound'] and e['upper_bound']<=h['upper_bound']
                    and (e['lower_bound']>h['lower_bound'] or e['upper_bound']<h['upper_bound'])),None)
    positive['first_full_enhanced_dominance_of_final_hybrid']=dominance
    write(HERE/'all_results.json',results)
    out=dict(passed=True,validated_new_packings=5,independent_exact_lp_certificates=certs,
             workers=1,budget_seconds=3600,pairs=pairs,positive_control=positive,full_batch_started=False)
    write(HERE/'analysis.json',out);print(json.dumps(out,indent=2))

if __name__=='__main__':main()
