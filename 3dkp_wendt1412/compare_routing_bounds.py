import json
import logging
import time
from pathlib import Path
from instance_io import load_instance
from exact_benders import exact_benders
from routing_bounds import completion_rows
logging.basicConfig(level=logging.INFO)
ins=load_instance('/Users/admin/python/3dkp_cvrp/instances/TRP/E-n51-50.json')
t=time.monotonic();cert=completion_rows(ins,13979)
print('Certificate:',cert['tsp_lower'],cert['merge_allowance'],len(cert['rows']), 'seconds',time.monotonic()-t,flush=True)
results=[]
for enabled in (False,True):
    history=[]
    def progress(s):
        row=dict(elapsed=s.elapsed_seconds,objective=s.objective,upper=s.objective_upper_bound,status=s.solver_status,cuts=s.benders_cuts)
        history.append(row);print(enabled,row,flush=True)
    s=exact_benders(ins,time_limit=120,workers=1,seed=0,routing_bounds=enabled,progress_callback=progress)
    results.append(dict(enabled=enabled,history=history))
    Path(__file__).with_name('benchmark_results.json').write_text(json.dumps(results,indent=2))
