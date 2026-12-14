from pathlib import Path
import shutil,hashlib,json
r=Path(__file__).resolve().parent
assert json.loads((r/'results/installed_verification.json').read_text())['passed']
dest=Path('/Users/admin/python/3dkp_cvrp/experiments/decomposed_oracle_resolution_20261206')
assert not dest.exists(),f'Archive already exists: {dest}'
manifest={str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in r.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
(r/'results/archive_manifest.json').write_text(json.dumps(dict(destination=str(dest),sha256=manifest),indent=2)+'\n')
shutil.copytree(r,dest,ignore=shutil.ignore_patterns('__pycache__'))
for name,sha in manifest.items():assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==sha,name
print('Archived and verified',len(manifest),'files at',dest)
