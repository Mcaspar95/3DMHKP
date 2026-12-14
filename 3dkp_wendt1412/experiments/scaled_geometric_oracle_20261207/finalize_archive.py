from pathlib import Path
import hashlib,json,shutil
r=Path(__file__).resolve().parent
app=Path('/Users/admin/python/3dkp_cvrp');archive=app/'experiments/scaled_geometric_oracle_20261207'
assert json.loads((r/'results/deployment_installed.json').read_text())['passed']
manifest=json.loads((r/'deployment_manifest.json').read_text())
for name,hashes in manifest.items():
 assert hashlib.sha256((app/name).read_bytes()).hexdigest()==hashes['after']
 if hashes['before'] is not None:assert hashlib.sha256((archive/'pre_install_backup'/name).read_bytes()).hexdigest()==hashes['before']
files={str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in r.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and p.name not in ('MANIFEST.sha256','archive_verification.json')}
(r/'MANIFEST.sha256').write_text(''.join(f'{digest}  {name}\n' for name,digest in sorted(files.items())))
shutil.copytree(r,archive,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name,digest in files.items():assert hashlib.sha256((archive/name).read_bytes()).hexdigest()==digest,name
assert (r/'MANIFEST.sha256').read_bytes()==(archive/'MANIFEST.sha256').read_bytes()
result=dict(verified_files=len(files),archive=str(archive),manifest_sha256=hashlib.sha256((r/'MANIFEST.sha256').read_bytes()).hexdigest(),installed_files_verified=len(manifest),backups_verified=True)
for folder in (r,archive):(folder/'results/archive_verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
