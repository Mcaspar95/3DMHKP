from pathlib import Path
import sys,sysconfig,importlib.util,os,time,json,csv,cProfile,pstats,io
import numpy as np
from scipy.sparse import save_npz,load_npz
R=Path(__file__).resolve().parent;version=sys.argv[1]
sys.path.insert(0,str(R/'snapshots'/version));os.environ['PACKING_BOUNDS_BACKEND']='native'
lib=R/'engines/after'/('_native_bounds'+sysconfig.get_config_var('EXT_SUFFIX'))
spec=importlib.util.spec_from_file_location('_native_bounds',lib);core=importlib.util.module_from_spec(spec);sys.modules['_native_bounds']=core;spec.loader.exec_module(core)
import native_packing_bounds as nb
import packing_integrated as integrated
import packing_bounds as pb
import packing_geometry as geometry
from ortools.sat.python import cp_model as cp
raw=list(csv.reader((R/'inputs/ep3-60-F-C-50.3kp').open()));C=tuple(map(int,raw[0][1:4]));items=[(tuple(map(int,x[2:5])),int(x[5])) for x in raw[1:] for _ in range(int(x[6]))]
data=dict(name='setup-profile',m=1,vehicles={0:C},items={i:d for i,(d,p) in enumerate(items)},revenues={i:p for i,(d,p) in enumerate(items)},allow_rotations=True)
payload=pb.prepare_instance(data);pb._dependencies()
fixture=R/'profiles/shared_matrix.npz';info=R/'profiles/shared_matrix.json'
if not fixture.exists():
 p,A,b,meta=nb.build(C,items,True,'enhanced');owners,dims=nb.orientations_for_model(C,items,True);initial=geometry.greedy_packing(payload,float('inf'))
 save_npz(fixture,A);info.write_text(json.dumps(dict(b=b.tolist(),owners=owners.tolist(),dims=dims.tolist(),initial=initial)))
A=load_npz(fixture);x=json.loads(info.read_text());b=np.array(x['b']);owners=np.array(x['owners']);dims=np.array(x['dims']);initial=x['initial'];lower=geometry.validate_packing(payload,initial);upper=nb.exact_volume_upper(C,items)[0]
pr=cProfile.Profile();t=time.perf_counter();pr.enable();model,*_=integrated.geometry_model(payload,A,b,owners,dims,initial,lower,upper);pr.disable();build=time.perf_counter()-t
s=io.StringIO();pstats.Stats(pr,stream=s).sort_stats('cumtime').print_stats(30);(R/f'profiles/{version}.profile.txt').write_text(s.getvalue())
t=time.perf_counter();fingerprint=__import__('hashlib').sha256(str(model.proto).encode()).hexdigest() if version=='before' else model.search_input_sha256;hashseconds=time.perf_counter()-t
solver=cp.CpSolver();solver.parameters.num_search_workers=1;solver.parameters.random_seed=0;solver.parameters.max_time_in_seconds=5;solver.parameters.log_search_progress=True;solver.parameters.log_to_stdout=False;logs=[];solver.log_callback=logs.append
status=solver.solve(model);(R/f'profiles/{version}.solver.log').write_text(''.join(logs))
result=dict(version=version,rows=A.shape[0],construction_seconds=build,fingerprint_seconds=hashseconds,model_constraints=len(model.proto.constraints),model_variables=len(model.proto.variables),reduction=getattr(model,'search_setup_stats',None),status=solver.status_name(status),branches=solver.num_branches,solver_seconds=solver.wall_time)
(R/f'profiles/{version}.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
