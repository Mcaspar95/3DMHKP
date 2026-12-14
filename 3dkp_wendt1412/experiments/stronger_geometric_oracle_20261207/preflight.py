from pathlib import Path
import random,itertools,json,subprocess,sys
r=Path(__file__).resolve().parent

def brute(items,profits,C,rotate):
 def fit(todo,placed):
  if not todo:return True
  for d in sorted(set(itertools.permutations(todo[0])) if rotate else {todo[0]}):
   for pos in itertools.product(*(range(c-s+1) for c,s in zip(C,d))):
    if all(any(pos[k]+d[k]<=q[k] or q[k]+s[k]<=pos[k] for k in range(3)) for q,s in placed):
     if fit(todo[1:],placed+[(pos,d)]):return True
  return False
 best=0
 for select in itertools.product((0,1),repeat=len(items)):
  value=sum(p for p,x in zip(profits,select) if x)
  if value>best and fit([d for d,x in zip(items,select) if x],[]):best=value
 return best
rng=random.Random(143);checked=[]
for case in range(4):
 C=(3,2,2);items=[tuple(rng.randint(1,3) for _ in range(3)) for _ in range(4)];profits=[rng.randint(1,9) for _ in items];name=f'grid-{case}'
 (r/'inputs'/(name+'.3kp')).write_text('dim,3,2,2\n'+''.join(f'box,{i},{d[0]},{d[1]},{d[2]},{p},1\n' for i,(d,p) in enumerate(zip(items,profits))))
 for rot in [False,True]:
  optimum=brute(items,profits,C,rot)
  for model in ['decomposed','integrated']:
   for version in ['before','after']:
    out=r/'results'/f'check-{case}-{int(rot)}-{model}-{version}.json'
    with (r/'results/preflight.log').open('a') as log:subprocess.run([sys.executable,str(r/'worker.py'),model,version,name,str(int(rot)),'--seconds','3','--empty-initial','--output',str(out)],check=True,stdout=log,stderr=subprocess.STDOUT)
    a=json.loads(out.read_text());assert (a['lower'],a['upper'],a['status'])==(optimum,optimum,'OPTIMAL'),a
    checked.append(dict(case=case,rotate=rot,model=model,version=version,optimum=optimum,branches=a['branches']))
(r/'results/preflight_summary.json').write_text(json.dumps(dict(passed=len(checked),checks=checked),indent=2)+'\n')
print('Passed',len(checked),'grid-enumerated end-to-end checks',flush=True)
