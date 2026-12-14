from pathlib import Path
import hashlib,json,subprocess,sys
R=Path(__file__).resolve().parent
for folder in [R,R/'decomposed_v2']:
 subprocess.run([sys.executable,str(folder/'verify_results.py')],check=True)
original=json.loads((R/'results/pairs.json').read_text())
revised=json.loads((R/'decomposed_v2/results/pairs.json').read_text())
final=[p for p in original if p['model']=='integrated']+revised
assert len(final)==12
cases={};manifest=[]
for pair in final:
 folder=R/'decomposed_v2' if pair['model']=='decomposed' else R
 for version in ['before','after']:
  path=folder/'runs'/f'{pair["name"]}.rot{int(pair["rotate"])}.{pair["model"]}.{version}.json'
  run=json.loads(path.read_text());key=(run['name'],run['rotate']);cases.setdefault(key,[]).append(run)
  manifest.append(dict(model=pair['model'],case=pair['name'],rotate=pair['rotate'],version=version,result=str(path.relative_to(R)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),protocol=str((folder/'protocol.json').relative_to(R))))
for key,runs in cases.items():
 assert len(runs)==4
 assert len({r['initial_hash'] for r in runs})==1,key
 assert max(r['lower'] for r in runs)<=min(r['upper'] for r in runs),key
(R/'results/final_pairs.json').write_text(json.dumps(final,indent=2)+'\n')
(R/'results/final_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(R/'results/final_verification.json').write_text(json.dumps(dict(runs=24,cases=6,paired_comparisons=12,source_audits_passed=True,common_initial_packings=True,intervals_cross_consistent=True,all_packings_certificates_validated=True),indent=2)+'\n')
print('Final 24-run panel verified across both frozen experiments.')
