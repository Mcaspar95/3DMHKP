"""Measure exact fixed-orientation Benders bounds from the verified dynamics incumbent."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import ortools
from instance_io import load_instance
from exact_benders import exact_benders, _solution, _validate
from metaheuristics import Placement
from bks_io import load_bks

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'
WARM=ROOT/'experiments/spring_cycles_UR90_long_continued/best_packing.json'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=float,default=300)
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/ep60_benders_no_rotations_300s')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    x=load_instance(SOURCE,gamma=0);data=json.loads(WARM.read_text())
    boxes=[Placement(b['id'],tuple(b['position']),tuple(b['dimensions'])) for b in data['boxes']]
    warm=_solution(x,{1:[0,*sorted(p.customer for p in boxes),0]},{1:boxes})
    _validate(x,warm,allow_rotations=False)
    assert warm.objective==data['revenue']==522608
    assert x['m']==1 and x['gamma']==0 and x.get('weight_capacity') is None
    snapshot=out/'source_snapshot';snapshot.mkdir();hashes={}
    for path in [Path(__file__).resolve(),ROOT/'exact_benders.py',ROOT/'routing_bounds.py',ROOT/'instance_io.py',ROOT/'metaheuristics.py',ROOT/'bks_io.py',SOURCE,WARM]:
        content=path.read_bytes();(snapshot/path.name).write_bytes(content);hashes[str(path)]=hashlib.sha256(content).hexdigest()
    (out/'manifest.json').write_text(json.dumps({'seconds':args.seconds,'workers':4,'seed':0,'allow_rotations':False,'initial_revenue':warm.objective,'master_seconds':10,'packing_seconds':30,'routing_bounds':True,'python':platform.python_version(),'ortools':ortools.__version__,'source_sha256':hashes},indent=2))
    history=[]
    def save(s,name):
        raw={'format':'3dkp-cvrp-bks-v1','instance':str(SOURCE),'instance_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'allow_rotations':False,'description':'Fixed-orientation exact Benders bound experiment. TIME_LIMIT is not an optimality proof.','solution':asdict(s)}
        temp=out/(name+'.tmp');temp.write_text(json.dumps(raw,indent=2));temp.replace(out/name)
    def progress(s):
        row={'seconds':s.elapsed_seconds,'status':s.solver_status,'incumbent':s.objective,'upper_bound':s.objective_upper_bound,'relative_gap':s.relative_gap,'cuts':s.benders_cuts,'iterations':s.search_steps,'boxes':len(s.served)}
        history.append(row);(out/'history.json').write_text(json.dumps(history,indent=2));save(s,'checkpoint.bks.json')
        print(json.dumps(row),flush=True)
    result=exact_benders(x,time_limit=args.seconds,workers=4,seed=0,warm_start=warm,use_bks=False,allow_rotations=False,progress_callback=progress)
    _validate(x,result,allow_rotations=False);save(result,'result.bks.json');load_bks(out/'result.bks.json')
if __name__=='__main__':main()
