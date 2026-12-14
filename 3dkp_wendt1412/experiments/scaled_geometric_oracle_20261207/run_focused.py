from pathlib import Path
import sys,json,time,subprocess
r=Path(__file__).resolve().parent
while not (r/'results/RUNNING.json').exists() or json.loads((r/'results/RUNNING.json').read_text())['state']!='complete':time.sleep(1)
results=[]
for i in range(6):
 for version in (['before','after'] if i%2==0 else ['after','before']):
  path=r/'runs'/f'fixed-selection-{i}-{version}.json'
  subprocess.run([sys.executable,str(r/'focused_worker.py'),version,str(i),'15',str(path)],check=True,timeout=40)
  results.append(json.loads(path.read_text()))
  (r/'results/fixed_selections.json').write_text(json.dumps(results,indent=2)+'\n')
print('COMPLETE',len(results),flush=True)
