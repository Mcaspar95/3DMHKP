"""Measure an individual rotation solve in a fresh process."""
import resource,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from run import load,write,now
from rotating import solve
name=sys.argv[1];budget=float(sys.argv[2])
r=solve(load(name),seconds=budget)
profile=dict(name=name,budget=budget,status=r['status'],lower_bound=r['lower_bound'],upper_bound=r['upper_bound'],
             seconds=r['seconds'],stats=r['stats'],peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
             measured_utc=now())
write(ROOT/'preflight'/f'{name}.profile.json',profile)
print(profile,flush=True)
