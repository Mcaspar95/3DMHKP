"""Summarize frozen benchmark outputs without rerunning the solvers."""
from pathlib import Path
import json,hashlib
r=Path(__file__).resolve().parent
protocol=json.loads((r/'protocol.json').read_text())
for name,expected in protocol['source_hashes'].items():
 assert hashlib.sha256((r/name).read_bytes()).hexdigest()==expected,name
for name,expected in protocol['harness_hashes'].items():
 assert hashlib.sha256((r/name).read_bytes()).hexdigest()==expected,name
pairs=json.loads((r/'results/pairs.json').read_text());assert len(pairs)==6
summary=[]
for pair in pairs:
 entry=dict(name=pair['name'],rotate=pair['rotate'])
 for version in ('before','after'):
  path=r/'runs'/f"{pair['name']}.rot{int(pair['rotate'])}.decomposed.{version}.json"
  data=json.loads(path.read_text());a={k:data[k] for k in ('status','wall_seconds','overrun_seconds','lower','upper','gap','branches','conflicts','peak_rss','role_totals','validated','certificates_verified')}
  a['oracle_details']=[{k:v for k,v in x.items() if k not in ('packing','incumbent','core')} for x in data['oracle_records']]
  entry[version]=a
 summary.append(entry)
(r/'results/analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['| Instance | Rotations | Before time / status | Candidate time / status | LB–UB (before → candidate) | Gap before → candidate | Branches before → candidate |','|---|---|---|---|---|---|---|']
for x in summary:
 b=x['before'];a=x['after'];lines.append(f"| {x['name']} | {'yes' if x['rotate'] else 'no'} | {b['wall_seconds']:.3f}s / {b['status']} | {a['wall_seconds']:.3f}s / {a['status']} | {b['lower']:,}–{b['upper']:,} → {a['lower']:,}–{a['upper']:,} | {100*b['gap']:.3f}% → {100*a['gap']:.3f}% | {b['branches']:,} → {a['branches']:,} |")
(r/'results/table.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
print('All frozen source and harness hashes verified.')
