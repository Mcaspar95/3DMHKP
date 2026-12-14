"""Run, independently audit, and record the authorized population experiment."""
import hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent;out=ROOT/'experiments/BL40_gradient_moves_300s'
bks=ROOT/'instances/BL40.bks.json';digest=hashlib.sha256(bks.read_bytes()).hexdigest()
try:
 with (ROOT/'experiments/BL40_gradient_moves_300s.launch.log').open('x') as log:
  subprocess.run([sys.executable,str(ROOT/'bl40_gradient_moves.py'),'--seconds','300','--output',str(out)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
 env=os.environ.copy();env['MPLCONFIGDIR']='/private/tmp/trp20-mpl'
 with (out/'analysis.log').open('w') as log:
  subprocess.run([sys.executable,str(ROOT/'plot_bl40_gradient_moves.py'),str(out)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 assert hashlib.sha256(bks.read_bytes()).hexdigest()==digest
 summary=json.loads((out/'summary.json').read_text())
 (out/'analysis_source.py').write_bytes((ROOT/'plot_bl40_gradient_moves.py').read_bytes())
 (out/'completion.json').write_text(json.dumps({'status':'complete','runs':8,'audited':summary['audited'],'feasible':len(summary['solutions']),'bks_sha256_unchanged':digest},indent=2))
except Exception:
 if out.exists():(out/'completion.json').write_text(json.dumps({'status':'failed','error':traceback.format_exc()},indent=2))
 raise
