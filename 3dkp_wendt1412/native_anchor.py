"""GUI/API adapter for the validated single-chain native Anchor-Repair engine."""
import ctypes as ct
from functools import lru_cache
import math
import os
from pathlib import Path
import random
import time
from native_build import library


@lru_cache(None)
def backend():
    root=Path(__file__).parent
    lib=ct.CDLL(str(library(root/'native_anchor_core.c',[root/'native_anchor_repair.h',
        root/'native_anchor_sa/src/incremental.h', root/'native_anchor_sa/src/projections.h',
        root/'native_anchor_sa/src/schedule.h'], tune_host=True)))
    from native_decoder import CBox
    ip=ct.POINTER(ct.c_int);up=ct.POINTER(ct.c_uint64)
    lib.na_create.argtypes=[ct.c_int,ip,ip,ip,ct.POINTER(ct.c_int64),ct.c_uint64]
    lib.na_create.restype=ct.c_void_p
    lib.na_free.argtypes=[ct.c_void_p]
    lib.na_advance.argtypes=[ct.c_void_p,ct.c_int,ct.c_double,ct.c_double]
    lib.na_advance.restype=ct.c_double
    lib.na_start_timed.argtypes=[ct.c_void_p,ct.c_double,ct.c_int]
    lib.na_start_timed.restype=ct.c_double
    lib.na_timed_slice.argtypes=[ct.c_void_p,ct.POINTER(ct.c_double)]
    lib.na_timed_slice.restype=ct.c_int
    lib.na_snapshot.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(CBox),ip,ip,up]
    return lib


def supported(instance, options):
    if os.environ.get('PACKING_PYTHON_REFERENCE')=='1':return False
    if (instance['m']!=1 or float(instance.get('gamma',1))!=0
            or instance.get('weight_capacity') is not None
            or options['population_size']!=1 or options['cotrans_probability']!=0
            or options['cooperative_interval']!=1 or not options['allow_unassigned']
            or options['constructive_seed'] or not 1<=len(instance['items'])<=200):return False
    if any(options[k] is not None for k in ('population_temperature_control',
            'individual_temperature_control','best_observer','diagnostics_observer')):return False
    seed=options['seed']
    if seed is not None and (not isinstance(seed,int) or not 0<=seed<2**64):return False
    profits=list(instance['revenues'].values())
    if not all(math.isfinite(p) and float(p).is_integer() and 0<=p<=2**31-1 for p in profits):return False
    dimensions=[*instance['items'].values(),*instance['vehicles'].values()]
    if not all(len(d)==3 and all(isinstance(v,int) and 0<v<2**29 for v in d) for d in dimensions):return False
    return (isinstance(options['iterations'],int) and isinstance(options['progress_interval'],int) and
            (options['initial_temperature'] is None or math.isfinite(options['initial_temperature'])))


def run(instance, options, lib):
    from dataclasses import replace
    from metaheuristics import Placement, Solution, _orientations, validate_solution
    from native_decoder import CBox
    ids=tuple(sorted(instance['items']));n=len(ids)
    choices=[_orientations(instance['items'][i],instance.get('allow_rotations',True)) for i in ids]
    flat=[v for opts in choices for d in [*opts,*([(0,0,0)]*(6-len(opts)))] for v in d]
    seed=options['seed'] if options['seed'] is not None else random.SystemRandom().getrandbits(64)
    ptr=lib.na_create(n,(ct.c_int*3)(*instance['vehicles'][1]),(ct.c_int*n)(*map(len,choices)),
        (ct.c_int*(18*n))(*flat),(ct.c_int64*n)(*(int(instance['revenues'][i]) for i in ids)),seed)
    if not ptr:raise MemoryError('Native Anchor initialization failed')
    temperature=options['initial_temperature']
    if temperature is None:temperature=max(1.,.05*sum(instance['revenues'].values()))
    temperature=float(temperature);completed=0;next_report=options['progress_interval']
    validated_best_value=None
    def solution(best):
        boxes=(CBox*n)();assignment=(ct.c_int*n)();order=(ct.c_int*n)();stats=(ct.c_uint64*2)()
        count=lib.na_snapshot(ptr,int(best),boxes,assignment,order,stats)
        if count<0:raise RuntimeError('Invalid native Anchor packing')
        packing=[Placement(ids[b.item],(b.x,b.y,b.z),(b.dx,b.dy,b.dz)) for b in boxes[:count]]
        served=sorted(p.customer for p in packing);value=sum(instance['revenues'][i] for i in served)
        route=[0]+[p.customer for p in packing]+([0] if packing else [])
        return Solution(value,value,0.,{1:route},{1:packing},served,tuple(assignment),tuple(order),
                        absolute_backend='historical-anchor'),stats
    def snapshot(final=False):
        nonlocal validated_best_value
        current,stats=solution(False);best,_=solution(True)
        if best.objective != validated_best_value:
            validate_solution(instance,best)
            validated_best_value=best.objective
        return replace(best if final else current,search_steps=stats[0],temperature=temperature,
            best_feasible_solution=best,population_members=(current,) if options['capture_population'] else (),
            population_unique=1,population_served_range=(len(current.served),len(current.served)),
            population_average_objective=current.objective,acceptance_rate=stats[1]/stats[0] if stats[0] else None)
    try:
        callback=options['progress_callback']
        if options.get('schedule'):
            temperature=lib.na_start_timed(ptr,options['time_limit'],options['schedule']=='relaxation')
            current_t=ct.c_double(temperature)
            if callback:callback(snapshot())
            stop=options['stop_callback']
            while not (stop and stop()):
                more=lib.na_timed_slice(ptr,ct.byref(current_t))
                temperature=current_t.value
                if not more:break
                if callback:callback(snapshot())
            return snapshot(True)
        if callback:callback(snapshot())
        started=time.monotonic()
        while completed<options['iterations']:
            if options['stop_callback'] is not None and options['stop_callback']():break
            limit=options['time_limit']
            if limit is not None and time.monotonic()-started>=limit:break
            control=options['temperature_control']
            if control is not None:
                requested=control()
                if requested is not None:
                    if requested<0:raise ValueError('temperature control must not return a negative value')
                    temperature=float(requested)
            # Per-step controls retain their original call semantics. Otherwise
            # amortize crossings in bounded blocks, ending exactly at reports.
            block=min(1 if control is not None or options['stop_callback'] is not None else 256,
                      options['iterations']-completed)
            if callback and options['progress_interval']>0:block=min(block,next_report-completed)
            temperature=lib.na_advance(ptr,block,temperature,options['cooling_rate']);completed+=block
            if callback and options['progress_interval']>0 and completed>=next_report:
                callback(snapshot());next_report+=options['progress_interval']
        return snapshot(True)
    finally:lib.na_free(ptr)
