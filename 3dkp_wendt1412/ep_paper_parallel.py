"""Run independent EP reconstruction seeds concurrently; optionally adopt seed 1.

The legacy driver is allowed to finish and save its first seed. Only then is
its dedicated process group stopped, preventing duplicate later seeds.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone


def atomic_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seconds', type=float, default=600)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--legacy-pid', type=int)
    args = parser.parse_args()
    if args.workers < 1 or args.seeds < 1 or args.seconds <= 0:
        parser.error('Positive workers, seeds and seconds required')
    source, run = args.source.resolve(), args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    if (run/'parallel-results.json').exists():
        raise FileExistsError('Parallel results already exist')
    sys.path.insert(0, str(source))
    import ep_paper_sa as paper
    instance = paper.load_instance(paper.INSTANCE, m=1, gamma=0)
    paper.verify_source(instance, paper.INSTANCE.with_suffix('.3kp'))
    payload = paper.encode(instance)
    binary = run/'ep_paper_parallel_solver'
    subprocess.run(['c++','-std=c++17','-O3','-Wall','-Wextra',str(source/'ep_paper_sa.cpp'),'-o',str(binary)],check=True)
    relax = json.loads(subprocess.check_output([str(binary),'relax'],input=payload,text=True))
    assert relax == {'upper_bound':604852,'n1':55}
    metadata = dict(instance=paper.INSTANCE.name, seconds_per_seed=args.seconds,
        seeds=args.seeds, workers=args.workers, shaded=True, mask_classes=7,
        t0=605, ts=3025, relaxation=relax, paper_best=550375,
        source_sha256=hashlib.sha256((source/'ep_paper_sa.cpp').read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(paper.INSTANCE.read_bytes()).hexdigest(),
        budget_note='600 wall seconds per seed for full run; concurrent CPU contention can reduce moves per seed',
        legacy_seed_1_adopted=bool(args.legacy_pid))
    rows = []
    legacy_done = not args.legacy_pid
    started = datetime.now(timezone.utc).isoformat()

    def worker(seed):
        result = json.loads(subprocess.check_output([str(binary),'search',str(args.seconds),str(seed),'55','7','1','0'],input=payload,text=True))
        paper.validate_record(instance,result,True)
        result['seed'] = seed
        return result

    def adopt_legacy():
        legacy = run/'results.json'
        while True:
            if legacy.exists():
                saved = json.loads(legacy.read_text())
                first = next((r for r in saved['results'] if r['seed']==1),None)
                if first is not None:
                    paper.validate_record(instance,first,True)
                    # Popen(start_new_session=True) made the verified legacy PID
                    # the group leader. Stop driver and any just-started seed 2.
                    os.killpg(args.legacy_pid,signal.SIGTERM)
                    atomic_json(run/'legacy-results-before-parallel.json',saved)
                    return first
            status_path = run/'results.status.json'
            if status_path.exists() and json.loads(status_path.read_text()).get('status')=='failed':
                raise RuntimeError('Legacy driver failed before seed 1 could be adopted')
            os.kill(args.legacy_pid,0)
            time.sleep(0.2)

    def save(active, state):
        status = dict(status=state, completed=len(rows),total=args.seeds,workers=args.workers,
            active_seeds=sorted(active),started_utc=started,updated_utc=datetime.now(timezone.utc).isoformat(),
            waiting_for_legacy_seed=not legacy_done)
        atomic_json(run/'parallel-results.status.json',status)
        data = dict(metadata=metadata,results=sorted(rows,key=lambda r:r['seed']))
        atomic_json(run/'parallel-results.json',data)
        if legacy_done:
            atomic_json(run/'results.json',data)
            atomic_json(run/'results.status.json',status)

    executor = cf.ThreadPoolExecutor(max_workers=args.workers)
    active = {}
    next_seed = 1
    try:
        if args.legacy_pid:
            active[executor.submit(adopt_legacy)] = 1
            next_seed = 2
        while next_seed <= args.seeds and len(active) < args.workers:
            active[executor.submit(worker,next_seed)] = next_seed
            next_seed += 1
        save(active.values(),'running')
        while active:
            done,_ = cf.wait(active,timeout=1,return_when=cf.FIRST_COMPLETED)
            for future in done:
                seed = active.pop(future)
                result = future.result()
                if args.legacy_pid and seed == 1:
                    legacy_done = True
                rows.append(result)
                print(json.dumps({k:v for k,v in result.items() if k not in ('positions','genome','inside','history')}),flush=True)
                if next_seed <= args.seeds:
                    active[executor.submit(worker,next_seed)] = next_seed
                    next_seed += 1
            save(active.values(),'running' if active else 'complete')
        values = [r['objective'] for r in rows]
        report = f'''# EP-60 paper reconstruction\n\n{args.seeds} seeds, {args.seconds:g} seconds per seed, up to {args.workers} concurrent workers.\n\nBest: {max(values):,}; mean: {statistics.mean(values):,.1f}; worst: {min(values):,}.\nPaper best: 550,375. Best gap: {100*(550375-max(values))/550375:.2f}%.\n\nAll packings independently decoded and validated. Wall-time budgets under concurrent execution may permit fewer moves than serial execution. See EP_PAPER_RECONSTRUCTION.md for remaining reproduction assumptions.\n'''
        (run/'results.md').write_text(report)
        (run/'parallel-results.md').write_text(report)
    except BaseException as exc:
        atomic_json(run/'parallel-results.status.json',dict(status='failed',error=str(exc),completed=len(rows)))
        raise
    finally:
        executor.shutdown(wait=True)


if __name__=='__main__':
    main()
