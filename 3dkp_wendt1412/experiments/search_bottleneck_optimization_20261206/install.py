"""Install the verified source set, refusing to overwrite concurrent edits."""
from pathlib import Path
import hashlib,json,os,shutil
R=Path(__file__).resolve().parent
app=Path('/Users/admin/python/3dkp_cvrp')
expected=json.loads((R/'deployment_expected.json').read_text())
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert json.loads((R/'results/final_verification.json').read_text())['runs']==24
for name,old in expected.items():
 p=app/name
 assert (digest(p) if p.exists() else None)==old, f'Concurrent change: {p}'
backup=R/'deployment_backups';backup.mkdir(exist_ok=True)
for name,old in expected.items():
 if old is not None:
  dest=backup/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(app/name,dest)
package=app/'packing_decomposed';assert not package.exists()
staging=app/f'.packing_decomposed.install-{os.getpid()}'
shutil.copytree(R/'deployment/packing_decomposed',staging)
os.replace(staging,package)
# Install dependencies before the integrated entry point.
order=['packing_cp_utils.py','packing_cp_oracle_legacy.py','packing_cp_oracle.py','native_bounds.cpp','native_packing_bounds.py','packing_integrated.py']
for name in order:
 target=app/name;temp=app/f'.{name}.install-{os.getpid()}'
 shutil.copy2(R/'deployment'/name,temp);os.replace(temp,target)
files={name:dict(before=expected[name],after=digest(app/name)) for name in expected}
for name in files:assert files[name]['after']==digest(R/'deployment'/name)
(R/'results/installation.json').write_text(json.dumps(dict(application=str(app),files=files,backups=str(backup)),indent=2)+'\n')
print('Installed',len(files),'verified source files; originals backed up.')
