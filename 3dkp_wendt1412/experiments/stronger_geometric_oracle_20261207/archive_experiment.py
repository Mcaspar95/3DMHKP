from pathlib import Path
import shutil,hashlib,json
r=Path(__file__).resolve().parent
assert json.loads((r/'compact/results/installed_verification.json').read_text())['passed']
for line in (r/'exports/SHA256SUMS').read_text().splitlines():
 sha,name=line.split('  ',1);assert hashlib.sha256((r/'exports'/name).read_bytes()).hexdigest()==sha,name
dest=Path('/Users/admin/python/3dkp_cvrp/experiments/stronger_geometric_oracle_20261207')
assert not dest.exists(),f'Archive already exists: {dest}'
manifest={str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in r.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
(r/'compact/results/archive_manifest.json').write_text(json.dumps(dict(destination=str(dest),sha256=manifest),indent=2)+'\n')
shutil.copytree(r,dest,ignore=shutil.ignore_patterns('__pycache__'))
for name,sha in manifest.items():assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==sha,name
print('Archived and verified',len(manifest),'files at',dest)
