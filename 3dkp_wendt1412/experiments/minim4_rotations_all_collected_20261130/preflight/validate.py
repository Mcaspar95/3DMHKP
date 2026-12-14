"""Independent grid oracle and representative rotation-model smoke tests."""
import itertools,json,random,resource,sys,time
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from rotating import solve
from packing_bounds import exact
from run import load,write,now

def instance(C,items,rotate=True):
    return dict(container=list(C),allow_rotations=rotate,items=[dict(dimensions=list(d),profit=p) for d,p in items])
def brute(data):
    C=data['container'];patterns=[]
    for item in data['items']:
        choices=set(itertools.permutations(item['dimensions'])) if data['allow_rotations'] else [tuple(item['dimensions'])]
        masks=set()
        for o in choices:
            for pos in itertools.product(*(range(C[k]-o[k]+1) for k in range(3))):
                mask=0
                for delta in itertools.product(*(range(s) for s in o)):
                    x,y,z=(pos[k]+delta[k] for k in range(3));mask|=1<<(x+C[0]*(y+C[1]*z))
                masks.add(mask)
        patterns.append((item['profit'],masks))
    @lru_cache(None)
    def dp(i,occupied):
        if i==len(patterns):return 0
        profit,masks=patterns[i]
        return max([dp(i+1,occupied)]+[profit+dp(i+1,occupied|m) for m in masks if not m&occupied])
    return dp(0,0)

def main():
    cases=[]
    for C in itertools.permutations((1,2,3)):cases.append(instance(C,[((1,2,3),11)]))
    for rotate in (False,True):cases.append(instance((3,2,1),[((2,1,1),1)]*3,rotate))
    cases.append(instance((3,3,2),[((1,2,3),5),((3,2,1),8),((2,3,1),2)]))
    cases.append(instance((3,3,2),[]))
    rng=random.Random(20261128)
    for rotate in (False,True):
        for _ in range(10):
            cases.append(instance((3,3,2),[(tuple(rng.randint(1,3) for _ in range(3)),rng.randint(1,9)) for i in range(4)],rotate))
    checks=[]
    for i,data in enumerate(cases):
        expected=brute(data);r=solve(data,seconds=15,force_search=True)
        assert (r['status'],r['lower_bound'],r['upper_bound'])==('OPTIMAL',expected,expected),(i,data,r)
        assert exact.validate_packing(exact.prepare(data),r['packing'])==expected
        checks.append(dict(case=i,optimum=expected,rotations=data['allow_rotations']))
    profiles=[]
    for name in ('ep3-20-C-C-50','ep3-40-U-R-90','ep3-60-U-R-90','ep3-60-F-R-50'):
        r=solve(load(name),seconds=15)
        assert r['rotations'] is True and r['solver_workers']==1
        assert exact.validate_packing(exact.prepare(load(name)),r['packing'])==r['lower_bound']<=r['upper_bound']
        profiles.append(dict(name=name,status=r['status'],lower_bound=r['lower_bound'],upper_bound=r['upper_bound'],
            seconds=r['seconds'],stats=r['stats'],process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2))
        print('PROFILE',profiles[-1],flush=True)
    write(ROOT/'preflight/validation.json',dict(passed=True,validated_utc=now(),independent_grid_cases=checks,representative_profiles=profiles))
    print('PASS',len(checks),'independent grid cases and',len(profiles),'representative instances',flush=True)

if __name__=='__main__':main()
