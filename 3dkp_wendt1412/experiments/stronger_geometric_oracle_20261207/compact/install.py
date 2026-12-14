"""Install the verified oracle revision without overwriting concurrent edits."""
from pathlib import Path
import hashlib,json,os,shutil
r=Path(__file__).resolve().parent;app=Path('/Users/admin/python/3dkp_cvrp')
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert json.loads((r/'results/final_verification.json').read_text())['passed']
for src,dst in [('packing_cp_oracle.py','packing_cp_oracle.py'),('packing_geometry.py','packing_geometry.py'),('decomposed_archive/exact.py','packing_decomposed/exact.py')]:
 assert digest(app/dst)==digest(r/'snapshots/before'/src),f'Concurrent application change: {dst}'
files=['packing_placement_oracle.py','packing_mim_oracle.py','packing_cp_oracle.py']
for name in files[:-1]:assert not (app/name).exists(),f'New module already exists: {name}'
protocol=json.loads((r/'protocol.json').read_text())
for name in files:assert digest(r/'snapshots/after'/name)==protocol['source_hashes']['snapshots/after/'+name]
manifest={};backup=r/'deployment_backups';backup.mkdir(exist_ok=True)
for name in files:
 old=digest(app/name) if (app/name).exists() else None
 if old:shutil.copy2(app/name,backup/name)
 temp=app/f'.{name}.install-{os.getpid()}'
 shutil.copy2(r/'snapshots/after'/name,temp);os.replace(temp,app/name)
 manifest[name]=dict(before=old,after=digest(app/name))
(r/'results/installation.json').write_text(json.dumps(dict(application=str(app),files=manifest,backups=str(backup)),indent=2)+'\n')
print('Installed three oracle modules; previous wrapper backed up.')
