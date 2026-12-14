"""Process-guarded equal-wall-clock comparison; no saved incumbents are loaded."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback

PATHS = ['instances/TRP/E-n51-29.json', 'instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json']


def worker(connection, path, seed, seconds, started, mode, population_size=4):
    try:
        from instance_io import load_instance
        from metaheuristics import validate_solution
        from integrated_search import IntegratedSearch
        from constructive_heuristics import HEURISTICS, run_heuristic
        data = load_instance(path)
        best = float('-inf')
        def publish(solution):
            nonlocal best
            validate_solution(data, solution)
            if solution.objective > best:
                best = solution.objective
                connection.send(('incumbent', time.monotonic()-started, solution))
        if mode.startswith('population_'):
            from population_persistent import PopulationPersistentSearch
            probability = {'population_p0': 0., 'population_p01': .1, 'population_p1': 1.,
                           'population_p1_fallback': 1., 'population_p1_calibrated': 1.,
                           'population_p1_long': 1., 'population_p1_long_calibrated': 1.}[mode]
            session = PopulationPersistentSearch(data, seed=seed, population_size=population_size,
                                                cotrans_probability=probability,
                                                repair_timeout_fallback=mode.endswith('_fallback'),
                                                cooperation_temperature='loss' if 'calibrated' in mode else 'fitness',
                                                cooperation_min_slice=.02 if '_long' in mode else .001)
        elif mode == 'sandwich':
            from sandwich_search import SandwichSearch
            session = SandwichSearch(data, seed=seed, inner_population_size=population_size)
        elif mode.startswith('persistent'):
            from persistent_search import PersistentSearch
            session = PersistentSearch(data, seed=seed, local_repair=mode != 'persistent_no_repair',
                                       repair_backend='mlx' if mode == 'persistent_mlx' else 'native')
        else:
            session = IntegratedSearch(data, seed=seed)
        publish(session.best)
        deadline = started + seconds - .10
        if mode.startswith('population_') or mode in ('integrated', 'sandwich', 'persistent', 'persistent_no_repair', 'persistent_mlx'):
            remaining = deadline-time.monotonic()
            if remaining > 0:
                result = session.advance(remaining, progress_callback=publish)
                publish(result)
            connection.send(('stats', {'steps': session.steps, 'operators': session.stats,
                                        'initial_objective': session.initial_objective,
                                        'restarts': getattr(session, 'restart_count', None),
                                        'restart_seconds': getattr(session, 'restart_seconds', None)}))
            if mode.startswith('population_') or mode == 'sandwich':
                connection.send(('population', session.diagnostics()))
            if getattr(session, 'mlx_insertion', None) is not None:
                connection.send(('gpu', session.mlx_insertion.stats))
        else:
            round_number = 0
            while time.monotonic() < deadline:
                for name in HEURISTICS:
                    if time.monotonic() >= deadline:
                        break
                    try:
                        result = run_heuristic(data, name, seed+round_number)
                        publish(result)
                        connection.send(('heuristic', {'name': name, 'seed': seed+round_number,
                            'objective': result.objective, 'seconds': result.elapsed_seconds}))
                    except (ValueError, RuntimeError) as exc:
                        if round_number == 0:
                            connection.send(('unsupported', {'name': name, 'reason': str(exc)}))
                round_number += 1
            connection.send(('stats', {'rounds': round_number}))
        connection.send(('done', time.monotonic()-started))
    except Exception:
        connection.send(('error', traceback.format_exc()))
    finally:
        connection.close()


def run(path, seed, seconds, mode, output, population_size=4):
    ctx = mp.get_context('spawn')
    receiving, sending = ctx.Pipe(duplex=False)
    started = time.monotonic()
    process = ctx.Process(target=worker, args=(sending, path, seed, seconds, started, mode, population_size))
    process.start()
    sending.close()
    best = None
    history, constructors, unsupported = [], [], []
    stats = {}
    completed = False
    error = None
    while time.monotonic()-started < seconds:
        if not receiving.poll(min(.02, max(0, seconds-(time.monotonic()-started)))):
            if not process.is_alive():
                break
            continue
        try:
            event = receiving.recv()
        except EOFError:
            break
        if event[0] == 'incumbent' and event[1] <= seconds:
            best = event[2]
            history.append({'seconds': event[1], 'objective': best.objective, 'served': len(best.served)})
        elif event[0] == 'heuristic': constructors.append(event[1])
        elif event[0] == 'unsupported': unsupported.append(event[1])
        elif event[0] == 'stats': stats = event[1]
        elif event[0] == 'gpu': stats['gpu'] = event[1]
        elif event[0] == 'population': stats['population'] = event[1]
        elif event[0] == 'error': error = event[1]
        elif event[0] == 'done':
            completed = True
            break
    search_seconds = time.monotonic()-started
    if process.is_alive() and not completed:
        process.terminate()
    process.join(timeout=2)
    if process.is_alive():
        process.kill()
        process.join()
    receiving.close()
    if error: raise RuntimeError(error)
    if best is None: raise RuntimeError('No validated incumbent arrived within budget')
    from instance_io import load_instance
    from metaheuristics import validate_solution
    from bks_io import save_bks
    data = load_instance(path)
    validate_solution(data, best)
    filename = f'{Path(path).stem}.{mode}.seed{seed}.bks.json'
    save_bks(output / filename, data, best)
    row = dict(instance=path, seed=seed, method=mode, budget_seconds=seconds,
               population_size=population_size if mode.startswith('population_') or mode == 'sandwich' else None,
               wall_seconds=search_seconds, hard_stop=not completed, objective=best.objective,
               revenue=best.revenue, travel_cost=best.travel_cost, served=len(best.served),
               history=history, stats=stats, constructors=constructors, unsupported=unsupported,
               solution=filename)
    print(json.dumps({k: v for k,v in row.items() if k not in ('history','constructors','unsupported','stats')}), flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds', type=float, default=300)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p.add_argument('--instances', nargs='+', default=PATHS)
    p.add_argument('--population-size', type=int, default=4)
    p.add_argument('--methods', nargs='+', choices=['heuristics', 'integrated', 'sandwich', 'persistent', 'persistent_no_repair', 'persistent_mlx', 'population_p0', 'population_p01', 'population_p1', 'population_p1_fallback', 'population_p1_calibrated', 'population_p1_long', 'population_p1_long_calibrated'], default=['heuristics', 'integrated'])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.seconds <= 0: p.error('--seconds must be positive')
    if args.population_size < 2: p.error('--population-size must be at least 2')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in args.instances:
        for seed in args.seeds:
            for mode in args.methods:
                rows.append(run(path, seed, args.seconds, mode, args.output, args.population_size))
                (args.output / 'results.json').write_text(json.dumps({'results': rows,
                    'timing': 'Parent wall clock includes process startup, imports, instance loading, initialization and in-search validation. Post-run audit and artifact writing are outside the search budget. Only validated incumbents timestamped within budget are eligible.',
                    'baseline': 'Repeated complete applicable constructor portfolio, changing the seed each round. No BKS or reference-route seeds.'}, indent=2)+'\n')


if __name__ == '__main__':
    main()
