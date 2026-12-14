import sys,subprocess
for args in [('generate','2000'),('fit',),('dev','100')]:subprocess.run([sys.executable,'-u','train.py',*args],check=True)
print('COMPLETE',flush=True)
