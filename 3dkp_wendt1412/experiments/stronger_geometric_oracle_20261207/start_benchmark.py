from pathlib import Path
import subprocess,sys,time
r=Path(__file__).resolve().parent
while '\nOK\n' not in (r/'results/new_tests.log').read_text():time.sleep(1)
subprocess.run([sys.executable,str(r/'run_all.py')],check=True)
