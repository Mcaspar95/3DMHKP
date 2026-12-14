"""Run the authorized long benchmark, then audit and plot; record completion."""
import hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
out=ROOT/'experiments/BL40_relations_block_1800s'
log=ROOT/'experiments/BL40_relations_block_1800s.launch.log'
bks=ROOT/'instances/BL40.bks.json'; digest=hashlib.sha256(bks.read_bytes()).hexdigest()
try:
    with log.open('x') as stream:
        subprocess.run([sys.executable,str(ROOT/'bl40_relations_block.py'),'--seconds','1800','--output',str(out)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        env=os.environ.copy();env['MPLCONFIGDIR']='/private/tmp/trp20-mpl'
        with (out/'analysis.log').open('w') as analysis:
            subprocess.run([sys.executable,str(ROOT/'plot_bl40_relations_long.py'),str(out)],cwd=ROOT,env=env,stdout=analysis,stderr=subprocess.STDOUT,check=True)
    assert hashlib.sha256(bks.read_bytes()).hexdigest()==digest,'BKS changed during run'
    summary=json.loads((out/'summary.json').read_text())
    (out/'analysis_source.py').write_bytes((ROOT/'plot_bl40_relations_long.py').read_bytes())
    (out/'completion.json').write_text(json.dumps({'status':'complete','audited_archives':80,'feasible':sum(r['feasible'] for r in summary['rows']),'bks_sha256_unchanged':digest},indent=2))
except Exception:
    error=traceback.format_exc()
    if out.exists(): (out/'completion.json').write_text(json.dumps({'status':'failed','error':error},indent=2))
    raise
