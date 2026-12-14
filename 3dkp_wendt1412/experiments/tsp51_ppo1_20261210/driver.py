import json,os,subprocess,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parent
try:
    assert json.loads((R/'preflight.json').read_text())['status']=='passed'
    assert (R/'prior.json').exists() and (R/'optimum.json').exists()
    for arm in ['prior','scratch']:
        subprocess.run([sys.executable,str(R/'train.py'),arm],cwd=R,env=dict(os.environ,TSP_ARM=arm),check=True)
    subprocess.run([sys.executable,str(R/'report.py')],cwd=R,check=True)
except BaseException:
    (R/'final_status.json').write_text(json.dumps(dict(status='failed',traceback=traceback.format_exc()),indent=2));raise
