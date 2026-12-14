import subprocess,sys,traceback
from pathlib import Path
from controller_utils import save
R=Path(__file__).resolve().parent
try:
    subprocess.run([sys.executable,str(R/'sweep.py')],check=True,cwd=R)
    subprocess.run([sys.executable,str(R/'finish.py')],check=True,cwd=R)
except BaseException:
    save(R/'final_status.json',dict(status='failed',traceback=traceback.format_exc()))
    raise
