"""Supplement MLX kernel timings with persistent-thread native CPU batches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from benchmark_mlx_graph import NativeBatch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--repeats',type=int,default=15)
    args=p.parse_args()
    data=json.loads((args.directory/'cases.json').read_text())
    prior=json.loads((args.directory/'results.json').read_text())
    rows=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count in sorted({r['batch'] for r in prior['results']}):
            states=data['states'][:count]
            parts=[states[k::args.workers] for k in range(min(count,args.workers))]
            batches=[NativeBatch(data['dimensions'],part) for part in parts]
            def run():
                pending=[pool.submit(batch.run) for batch in batches]
                for f in pending:f.result()
            run();run()
            times=[]
            for _ in range(args.repeats):
                start=time.perf_counter();run();times.append((time.perf_counter()-start)*1000)
            rows.append(dict(batch=count,workers=len(parts),median_ms=statistics.median(times),samples_ms=times))
            for batch in batches:batch.close()
    output=dict(workers=args.workers,logical_cpus=os.cpu_count(),results=rows,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Persistent Python thread pool, one native C batch call per shard; timings include submission/wait overhead. ctypes releases the GIL; graph handles are disjoint between threads.')
    (args.directory/'cpu_threads.json').write_text(json.dumps(output,indent=2)+'\n')
    (args.directory/'source_snapshot'/Path(__file__).name).write_text(Path(__file__).read_text())
    for r in rows:print(r['batch'],round(r['median_ms'],4))


if __name__=='__main__':main()
