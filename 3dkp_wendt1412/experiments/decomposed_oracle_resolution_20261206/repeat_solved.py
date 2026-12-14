from pathlib import Path
import sys,json,time,subprocess,statistics
r=Path(__file__).resolve().parent
while not (r/'probes/overload.json').exists():time.sleep(1)
results=[]
for i in range(3):
 for version in (['after','before'] if i%2==0 else ['before','after']):
  path=r/'runs'/f'repeat-60fixed-{i}-{version}.json'
  subprocess.run([sys.executable,str(r/'worker.py'),'decomposed',version,'ep3-60-F-C-50','0','--seconds','60','--output',str(path)],check=True,timeout=100)
  x=json.loads(path.read_text());assert (x['status'],x['lower'],x['upper'])==('OPTIMAL',467730,467730)
  results.append(dict(repetition=i,version=version,seconds=x['wall_seconds'],branches=x['branches'],initial_hash=x['initial_hash']))
assert len({x['initial_hash'] for x in results})==1
med={v:statistics.median(x['seconds'] for x in results if x['version']==v) for v in ('before','after')}
(r/'results/repeated_solved.json').write_text(json.dumps(dict(results=results,median_seconds=med,speedup=med['before']/med['after']),indent=2)+'\n')
print(med,'speedup',med['before']/med['after'],flush=True)
