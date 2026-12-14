"""Install the tested two-file revision, rejecting concurrent source changes."""
from pathlib import Path
import json,hashlib,shutil,os
R=Path(__file__).resolve().parent;app=Path('/Users/admin/python/3dkp_cvrp')
files={'packing_cp_oracle.py':'packing_cp_oracle.py','decomposed_archive/exact.py':'packing_decomposed/exact.py'}
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert len(json.loads((R/'results/pairs.json').read_text()))==6
assert len(json.loads((R/'results/fixed_selections.json').read_text()))==12
assert json.loads((R/'results/preflight_summary.json').read_text())['passed']==32
protocol=json.loads((R/'protocol.json').read_text())
for source,target in files.items():
 assert digest(app/target)==digest(R/'snapshots/before'/source),f'Concurrent application change: {target}'
 assert digest(R/'snapshots/after'/source)==protocol['source_hashes']['snapshots/after/'+source],f'Candidate changed since benchmark: {source}'
manifest={}
for source,target in files.items():
 backup=R/'deployment_backups'/target;backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(app/target,backup)
 temp=app/Path(target).parent/f'.{Path(target).name}.install-{os.getpid()}'
 shutil.copy2(R/'snapshots/after'/source,temp);os.replace(temp,app/target)
 manifest[target]=dict(before=digest(backup),after=digest(app/target))
 assert manifest[target]['after']==digest(R/'snapshots/after'/source)
(R/'results/installation.json').write_text(json.dumps(dict(application=str(app),files=manifest,backups=str(R/'deployment_backups')),indent=2)+'\n')
print('Installed two verified source files; originals backed up.')
