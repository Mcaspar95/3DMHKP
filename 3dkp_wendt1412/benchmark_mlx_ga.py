"""Short reproducible pilot; records actual search gains over searchable seeds."""
import argparse
import csv
import time
from pathlib import Path
from instance_io import load_instance
from mlx_ga import mlx_genetic_algorithm
from metaheuristics import validate_solution

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instances',nargs='+',type=Path)
    parser.add_argument('--seconds',type=float,default=5)
    parser.add_argument('--seeds',nargs='+',type=int,default=[1,2,3])
    parser.add_argument('--population',type=int,default=128)
    parser.add_argument('--output',type=Path,default=Path('mlx_ga_results.csv'))
    args=parser.parse_args()
    rows=[]
    for path in args.instances:
        instance=load_instance(path)
        mlx_genetic_algorithm(instance,population_size=args.population,generations=1,seed=0)
        for seed in args.seeds:
            start=time.perf_counter()
            result=mlx_genetic_algorithm(instance,population_size=args.population,generations=10**9,
                                         time_limit=args.seconds,seed=seed)
            elapsed=time.perf_counter()-start
            if result.is_feasible:validate_solution(instance,result)
            row=dict(instance=path.stem,seed=seed,initial_revenue=result.initial_feasible_revenue,
                     revenue=result.revenue,feasible=result.is_feasible,violation=result.constraint_violation,
                     generations=result.search_steps,total_seconds=elapsed,population=args.population)
            rows.append(row)
            with args.output.open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader();writer.writerows(rows)
            print(row,flush=True)

if __name__=='__main__':main()
