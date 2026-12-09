"""Standalone exact 3DKP command line: JSON or Egeblad .3kp input."""
import argparse,csv,json
from pathlib import Path
from .exact import solve_exact
from .deferred import solve_deferred
from .cli import solver_output_to_stderr


def load(path):
    if path.suffix.lower()!='.3kp':return json.loads(path.read_text())
    with path.open() as f:rows=[r for r in csv.reader(f) if r]
    if rows[0][0].strip()!='dim':raise ValueError('Expected dim header in .3kp file')
    return dict(name=path.stem,container=list(map(int,rows[0][1:4])),allow_rotations=True,
                items=[dict(id=r[1].strip(),dimensions=list(map(int,r[2:5])),profit=int(r[5]),copies=int(r[6])) for r in rows[1:]])


def main(argv=None):
    parser=argparse.ArgumentParser(description='Exact 3DKP with bound-stack master, packing oracle and infeasibility cuts')
    parser.add_argument('input',type=Path)
    parser.add_argument('--time-limit',type=float,default=30,help='Total cooperative budget including construction (seconds)')
    parser.add_argument('--stage',choices=['volume','baseline','floor_mixed','rounding_mixed','data_mixed','full'],default='full')
    parser.add_argument('--master-seconds',type=float,default=3,help='Initial master-solve slice')
    parser.add_argument('--oracle-seconds',type=float,default=3,help='Initial oracle-solve slice; UNKNOWN doubles it')
    parser.add_argument('--search',choices=['blocking','deferred'],default='blocking')
    parser.add_argument('--queue-slice-max',type=float,default=60)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--oracle',choices=['cp-sat','scip-auto','scip-placement','scip-position','gurobi-auto','gurobi-placement','gurobi-position'],default='cp-sat')
    parser.add_argument('--placement-limit',type=int,default=100000,help='Maximum complete placement variables before fallback/UNKNOWN')
    parser.add_argument('--core-seconds',type=float,default=0,help='Maximum seconds per Gurobi core reduction; zero disables')
    parser.add_argument('--core-trial-seconds',type=float,default=.5)
    parser.add_argument('--core-budget-fraction',type=float,default=.2)
    parser.add_argument('--fixed-orientations',action='store_true')
    parser.add_argument('--warm-start',type=Path,help='Previous result JSON with a packing field')
    parser.add_argument('--output','-o',type=Path)
    args=parser.parse_args(argv)
    try:
        instance=load(args.input)
        if args.fixed_orientations:instance['allow_rotations']=False
        warm=None if args.warm_start is None else json.loads(args.warm_start.read_text())['packing']
        with solver_output_to_stderr():
            solve=solve_deferred if args.search=='deferred' else solve_exact
            extra={'queue_slice_max':args.queue_slice_max} if args.search=='deferred' else {}
            result=solve(instance,args.time_limit,args.stage,args.master_seconds,args.oracle_seconds,args.seed,warm_start=warm,oracle_backend=args.oracle,placement_limit=args.placement_limit,core_seconds=args.core_seconds,core_trial_seconds=args.core_trial_seconds,core_budget_fraction=args.core_budget_fraction,**extra)
        text=json.dumps(result,indent=2,allow_nan=False)+'\n'
        if args.output:args.output.write_text(text)
        else:print(text,end='')
        return 0
    except (OSError,ValueError,RuntimeError,KeyError) as exc:parser.exit(2,f'packing-exact: {exc}\n')

if __name__=='__main__':raise SystemExit(main())
