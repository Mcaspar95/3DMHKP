import subprocess,sys,json,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parent
try:
    for arm in ['prior','scratch']:
        (R/'status.json').write_text(json.dumps(dict(status='running',arm=arm,phase='resume_training',time=time.time())))
        subprocess.run([sys.executable,str(R/arm/'run.py')],cwd=R/arm,check=True)
    subprocess.run([sys.executable,str(R/'schedules.py')],cwd=R,check=True)
    subprocess.run([sys.executable,str(R/'compare.py')],cwd=R,check=True)
except BaseException:
    (R/'final_status.json').write_text(json.dumps(dict(status='failed',traceback=traceback.format_exc()),indent=2))
    raise
