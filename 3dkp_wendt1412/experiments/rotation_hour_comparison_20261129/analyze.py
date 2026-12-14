"""Independently validate geometry/pairing and compare wall and search clocks."""
import hashlib
import json
from pathlib import Path
import sys

from run import HERE, OLD, NAMES, VARIANTS, digest, load, write
sys.path.insert(0, str(HERE / 'src'))
from packing_bounds import prepare_instance
from packing_geometry import validate_packing


def state_at(events, limit, field='elapsed'):
    eligible = [e for e in events if e[field] <= limit + 1e-6]
    if not eligible:
        raise ValueError('No event before checkpoint')
    e = eligible[-1]
    return dict(lower=e['lower_bound'], upper=e['upper_bound'],
                gap=(e['upper_bound']-e['lower_bound'])/max(1,e['lower_bound']))


def main():
    protocol = json.loads((HERE / 'protocol.json').read_text())
    previous = json.loads((OLD / 'protocol.json').read_text())
    assert protocol['sources'] == previous['sources']
    assert all(h == previous['inputs'][n] for n,h in protocol['inputs'].items())
    assert all(protocol[k] == previous[k] for k in ('python','ortools','highs','numpy','scipy'))
    results = json.loads((HERE / 'results.json').read_text())
    assert len(results) == 4
    assert {(r['name'],r['variant']) for r in results} == {(n,v) for n in NAMES for v in VARIANTS}
    for file, sha in protocol['sources'].items():
        assert digest(HERE / 'src' / file) == sha
    assert digest(HERE / 'run.py') == protocol['runner_sha256']
    events = {}
    for r in results:
        name, variant = r['name'], r['variant']
        assert digest(HERE/'inputs'/(name+'.3kp')) == protocol['inputs'][name]
        assert digest(HERE/(name+'_start.json')) == protocol['starts'][name]
        payload = prepare_instance(load(name))
        assert validate_packing(payload,r['packing']) == r['lower_bound'] <= r['upper_bound']
        start = json.loads((HERE/(name+'_start.json')).read_text())
        assert validate_packing(payload,start['packing']) == r['initial_lower']
        assert hashlib.sha256(json.dumps(start['packing'],sort_keys=True).encode()).hexdigest() == r['initial_packing_sha256']
        assert r['rotations'] and r['stats']['workers'] == 1 and r['stats']['seed'] == 0
        assert r['budget_seconds'] == 3600 and r['seconds'] <= 3602
        if r['status'] == 'OPTIMAL':
            assert r['upper_bound'] == r['lower_bound']
        es = [json.loads(line) for line in (HERE/f'{name}_{variant}.events.jsonl').read_text().splitlines()]
        assert es[-1]['event'] == 'finished'
        for a,b in zip(es,es[1:]):
            assert b['elapsed']>=a['elapsed'] and b['lower_bound']>=a['lower_bound'] and b['upper_bound']<=a['upper_bound']
        assert es[-1]['lower_bound']==r['lower_bound'] and es[-1]['upper_bound']==r['upper_bound']
        events[(name,variant)] = es
    comparisons = []
    for name in NAMES:
        rs = {r['variant']:r for r in results if r['name']==name}
        assert len({r['initial_packing_sha256'] for r in rs.values()}) == 1
        starts = {v:next(e for e in events[(name,v)] if e['event']=='solve_started') for v in VARIANTS}
        common_wall = min(events[(name,v)][-1]['elapsed']-starts[v]['elapsed'] for v in VARIANTS)
        common_cpu = min(events[(name,v)][-1]['process_cpu_seconds']-starts[v]['process_cpu_seconds'] for v in VARIANTS)
        target = min(rs[v]['lower_bound'] for v in VARIANTS)
        hit = {v:next(e for e in events[(name,v)] if e['lower_bound']>=target) for v in VARIANTS}
        comparisons.append(dict(name=name, initial_lower=rs['v1']['initial_lower'],
            common_final_lower=target,
            time_to_common_lower={v:dict(total_wall_seconds=hit[v]['elapsed'],
                search_wall_seconds=max(0,hit[v]['elapsed']-starts[v]['elapsed']),
                search_cpu_seconds=max(0,hit[v]['process_cpu_seconds']-starts[v]['process_cpu_seconds'])) for v in VARIANTS},
            checkpoints={str(t):{v:state_at(events[(name,v)],t) for v in VARIANTS}
                         for t in (60,300,900,1800,3600)},
            common_search_wall_seconds=common_wall,
            at_common_search_wall={v:state_at(events[(name,v)],starts[v]['elapsed']+common_wall) for v in VARIANTS},
            common_search_cpu_seconds=common_cpu,
            at_common_search_cpu={v:state_at(events[(name,v)],starts[v]['process_cpu_seconds']+common_cpu,'process_cpu_seconds') for v in VARIANTS},
            setup_wall_seconds={v:rs[v]['stats']['setup_seconds'] for v in VARIANTS},
            search_wall_seconds={v:rs[v]['stats']['solver_seconds'] for v in VARIANTS},
            search_cpu_seconds={v:events[(name,v)][-1]['process_cpu_seconds']-starts[v]['process_cpu_seconds'] for v in VARIANTS},
            final={v:dict(lower=rs[v]['lower_bound'],upper=rs[v]['upper_bound'],gap=rs[v]['gap'],status=rs[v]['status']) for v in VARIANTS}))
    out = dict(passed=True, validated_packings=4, paired_instances=2, workers=1,
               seconds_per_run=3600, sources_verified=True, short_pilot_inputs_sources_versions_match=True,
               comparisons=comparisons,
               full_batch_started=False,
               limitations='One seed, one repeat, four concurrent local processes. Equal search-clock checkpoints are diagnostic, not independent reruns or CPU-affinity guarantees.')
    write(HERE/'analysis.json',out)
    print(json.dumps(out,indent=2))


if __name__ == '__main__':
    main()
