"""Verify actual ten-second deadlines and both prescribed temperature mappings."""
import json,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parent
code='''
import json,math
from environment import AnchorEnv,ROOT
import environment
arm=ROOT.name
if arm=='scratch':
 def forbidden(*args):raise AssertionError('Prior consulted')
 environment.reference_mu=forbidden
folder=ROOT.parent/'checks'/arm
e=AnchorEnv(core=0 if arm=='prior' else 1,budget=10,interval=.5)
e.configure(folder,1234567);e.reset()
for k in range(20):e.step([0.])
actions=[json.loads(line) for line in (folder/'actions.jsonl').read_text().splitlines()]
assert len(actions)==20
for k,a in enumerate(actions):
 expected=112*(28/112)**(k/19) if arm=='prior' else math.sqrt(.1*31661.15)
 assert math.isclose(a['temperature'],expected,rel_tol=1e-12)
 assert k*.5<=a['seconds']<(k+1)*.5
r=json.loads((folder/'result.json').read_text())
assert r['budget_seconds']==10 and 10<=r['elapsed_seconds']<10.25
print(arm,'ten-second timing, mapping and packing audit passed',flush=True)
'''
if __name__=='__main__':
    processes=[subprocess.Popen([sys.executable,'-c',code],cwd=R/arm) for arm in ['prior','scratch']]
    assert all(p.wait()==0 for p in processes)
    (R/'preflight.json').write_text(json.dumps(dict(status='passed',actual_timed_runs=2,
        budget=10,decisions=20,interval=.5,geometric_prior_exact=True,scratch_no_prior=True),indent=2))
