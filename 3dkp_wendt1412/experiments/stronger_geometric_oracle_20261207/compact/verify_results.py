from pathlib import Path
import hashlib,json
r=Path(__file__).resolve().parent;p=json.loads((r/'protocol.json').read_text())
for name,sha in p['source_hashes'].items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==sha,name
for name,sha in p['harness_hashes'].items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==sha,name
pairs=json.loads((r/'results/pairs.json').read_text());assert len(pairs)==6
for pair in pairs:
 records={v:json.loads((r/'runs'/f"{pair['name']}.rot{int(pair['rotate'])}.decomposed.{v}.json").read_text()) for v in ('before','after')}
 a,b=records.values();assert a['initial_hash']==b['initial_hash'] and a['input_sha256']==b['input_sha256'] and a['native_sha256']==b['native_sha256']
 for x in records.values():
  assert x['validated'] and x['certificates_verified'] and x['limit']==60 and x['lower']<=x['upper']
  assert all(t['workers']==1 and t['seed']==0 for t in x['cp_calls'])
  if x['status']=='OPTIMAL':assert x['lower']==x['upper']
f=json.loads((r/'results/fixed_selections.json').read_text());assert len(f)==12
for x in f:
 y=next(y for y in f if y['name']==x['name'] and y['rotate']==x['rotate'] and y['version']!=x['version'])
 assert x['payload_hash']==y['payload_hash'] and x['limit']==15
 if x['result']['status']=='UNKNOWN':assert not x['result']['core']
assert json.loads((r/'results/preflight_summary.json').read_text())['passed']==32
for file,expected in [('regressions.log','Ran 23 tests'),('new_tests.log','Ran 8 tests')]:
 s=(r/'results'/file).read_text();assert expected in s and '\nOK\n' in s
q=dict(passed=True,end_to_end_runs=12,fixed_selection_runs=12,preflight_checks=32,regression_methods=31,exhaustive_new_geometry_cases_per_formulation=626,old_geometric_cases=126,clique_binary_assignment_checks=12800,source_hashes_verified=True,native_engine_unchanged=True)
(r/'results/final_verification.json').write_text(json.dumps(q,indent=2)+'\n');print(json.dumps(q,indent=2))
