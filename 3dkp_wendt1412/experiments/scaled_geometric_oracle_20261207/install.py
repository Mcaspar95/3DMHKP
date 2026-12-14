"""Install the tested optional strategy with guarded backups and an archive."""
from pathlib import Path
import hashlib,json,shutil,datetime
r=Path(__file__).resolve().parent;app=Path('/Users/admin/python/3dkp_cvrp')
manifest=json.loads((r/'deployment_manifest.json').read_text())
assert json.loads((r/'results/RUNNING.json').read_text())==dict(state='complete',pairs=6)
assert json.loads((r/'results/deployment_staged.json').read_text())['passed']
for name,hashes in manifest.items():
 p=app/name
 actual=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
 assert actual==hashes['before'],f'Application changed since staging: {name}'
 assert hashlib.sha256((r/'deployment'/name).read_bytes()).hexdigest()==hashes['after']
archive=app/'experiments/scaled_geometric_oracle_20261207'
assert not archive.exists(),f'Archive already exists: {archive}'
shutil.copytree(r,archive,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
backup=archive/'pre_install_backup'
for name,hashes in manifest.items():
 p=app/name
 if p.exists():
  q=backup/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
for name,hashes in manifest.items():
 p=app/name;shutil.copy2(r/'deployment'/name,p)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes['after']
record=dict(installed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),application=str(app),archive=str(archive),default_strategy='mim',optional_strategy='bar',files=manifest)
(r/'results/install.json').write_text(json.dumps(record,indent=2)+'\n')
(archive/'results/install.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
