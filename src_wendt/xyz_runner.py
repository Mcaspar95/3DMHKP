"""CPU-only command-line orchestration around the extracted XYZ kernels."""
import time
from cpu_support import audit_xyz,save
from rotation_population import NativeRotationPopulation,audit_rotations,packing
from target_population import NativeTargetReference,special_summary
from xyz_initialization import initial_search_population


def run(instance,out,seed,seconds,rotations,chains=1,workers=1,targeted=False):
    setup=time.perf_counter()
    initial=initial_search_population(instance,chains,seed,'xyz_start','base')
    rotation_percent=20 if rotations else 0
    def create():
        return (NativeTargetReference(initial,percent=10,rotation_percent=rotation_percent) if targeted else
                NativeRotationPopulation(initial,workers=workers,rotation_percent=rotation_percent))
    total=sum(initial['profits'])
    def temperature(e):return max(1,round(.05*total*1024*.002**min(1,e/seconds)))
    # Compile/warm a discarded state, then start with the unchanged initial state.
    warm=create()
    try:warm.set_schedule([temperature(0)]);warm.advance(1)
    finally:warm.close()
    pop=create()
    def summary():
        row=special_summary(pop.meta_rows(),list(pop.counts)) if targeted else pop.summary()
        row['mean_current']=sum(m[1] for m in pop.meta_rows())/chains
        return row
    try:
        chosen=packing(initial,pop.winner());audit_xyz(instance,chosen)
        history=[dict(seconds=0,**summary())];next_report=.5;next_cool=0.;last_temperature=None
        setup_seconds=time.perf_counter()-setup;cpu=time.process_time();start=time.perf_counter()
        while True:
            elapsed=time.perf_counter()-start
            if elapsed>=seconds:break
            if elapsed>=next_cool:
                last_temperature=temperature(elapsed);pop.set_schedule([last_temperature]);next_cool=elapsed+.25
            pop.advance(16)
            elapsed=time.perf_counter()-start
            if elapsed>=next_report or elapsed>=seconds-.05:
                row=summary();candidate=packing(initial,pop.winner()) if row['best']>chosen['profit'] else None
                observed=time.perf_counter()-start
                if observed<=seconds:
                    if candidate:chosen=candidate
                    history.append(dict(seconds=observed,**row));save(out/'history.json',history)
                next_report=elapsed+.5
        elapsed=time.perf_counter()-start;cpu_seconds=time.process_time()-cpu
        state=pop.snapshot();audit_rotations(initial,state);audit_xyz(instance,chosen)
        result=dict(solver='xyz-targeted' if targeted else 'xyz',status='complete',seed=seed,rotations=rotations,
            chains=chains,workers=workers,budget_seconds=seconds,elapsed_seconds=elapsed,setup_seconds=setup_seconds,
            cpu_seconds=cpu_seconds,revenue=chosen['profit'],packing=chosen['packing'],
            history=history,final_summary=summary(),initialization=initial['initialization'],
            cooperation=False,temperature_q1024=last_temperature,audited=True)
        save(out/'result.json',result)
        return result
    finally:pop.close()
